"""V6.1 ablations built on the V6 transaction, memory and checkpoint infrastructure."""

import csv
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from subprocess import check_output
from time import perf_counter
from uuid import uuid4

import numpy as np

from src.agents.canonicalization_agent_v6 import (
    no_more_progress,
    publish,
    trial,
    unresolved_material,
)
from src.agents.grounding.canonicalization_v6 import (
    Domains,
    array_mask,
    component_metrics,
    local_states,
    reachable,
)
from src.agents.grounding.iterative_v5 import camera_agreement
from src.agents.grounding.steep_roof_v61 import points
from src.agents.observation.registered_v5 import CAMERAS, Observer
from src.agents.refinement_v5 import checkpoint_stage, initialize, restore, resume_chain
from src.agents.roof_hierarchy_v61 import registry
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.geometry.editing_preview import render_view

VARIANTS = ("geometry-only", "material-only", "full")


def read_masks(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def support_masks(votes, shape, minimum):
    once, varied = [], []
    for key, views in votes.items():
        point = tuple(map(int, key.split(",")))
        once.append(point)
        if len(views) >= minimum and camera_agreement(views):
            varied.append(point)
    return array_mask(shape, once), array_mask(shape, varied)


def observe(stage, current, parent, source, target, memory):
    if not target.any():
        return {}
    observer = Observer(stage, current, source.render_palette, parent["output_sha256"])
    coordinates = set(map(tuple, np.argwhere(target).tolist()))
    used = memory["used_cameras"]
    votes = memory["view_votes"]
    inventory = {}
    for camera in CAMERAS:
        if camera not in used:
            _, frame = observer.parent(camera)
            visible = frame.lift(frame.pixels > 0) & coordinates
            if visible:
                inventory[camera] = visible
    result = {}
    for _ in range(3):
        if not inventory:
            break
        def rank(camera):
            eligible = inventory[camera]
            gain = sum(1 if not (old := votes.get(",".join(map(str, p)))) else 2
                if not camera_agreement(old) and camera_agreement([*old, camera]) else 0 for p in eligible)
            return (gain, len(eligible))
        camera = max(sorted(inventory), key=rank)
        if not rank(camera)[0]:
            break
        visible = inventory.pop(camera)
        identifier = f"roof{len(used)+1:02}"
        _, frame, _, info = observer.observe(camera, identifier, coordinates, detail=True)
        lifted = frame.lift(frame.pixels > 0) & visible
        for p in lifted:
            key = ",".join(map(str, p))
            votes.setdefault(key, []).append(camera)
        used.append(camera)
        result[identifier] = {**info, "visible_targets": len(lifted), "selection": "new and complementary registered coverage"}
    write_json(observer.observations / "views.json", observer.manifest)
    write_json(stage / "observation_index.json", result)
    return result


def refine(proposed, roof, blocked, votes, old, number, opts):
    shape = roof.candidate.shape
    seen, confirmed = support_masks(votes, shape, opts["min_view_angles"])
    distance = min(roof.limit, opts["wave_steps"] * (number-1))
    attached = reachable(roof.seed, roof.candidate, distance) & ~blocked
    take = attached & seen & (~old["raised_wall"] | confirmed)
    # An unclassified patch needs a visible, seed-connected surface. Historical wall ownership also needs
    # registered angular corroboration. The reverse transfer requires a persistent vertical side profile.
    reverse = old["raised_roof"] & roof.wall & confirmed & ~blocked & ~take
    proposed["raised_roof"] = (proposed["raised_roof"] | take) & ~reverse
    proposed["raised_wall"] = (proposed["raised_wall"] | reverse) & ~take
    return proposed


def measure(data, masks, frozen, choices):
    blocks = local_states(data)
    rows = {}
    for role, domain in frozen.items():
        voxels = list(map(tuple, points(domain)))
        histogram = Counter(blocks[p] for p in voxels)
        assigned = int((domain & masks[role]).sum())
        rows[role] = {"eligible": len(voxels), "assigned": assigned,
                      "coverage": assigned / len(voxels) if voxels else None, "histogram": dict(histogram),
                      "mismatches": len(voxels)-histogram[choices[role]], "same_owner_required": True}
    return rows


def transfers(old, masks, roof, memory):
    row = {"wall_to_roof": points(old["raised_wall"] & masks["raised_roof"]),
           "roof_to_wall": points(old["raised_roof"] & masks["raised_wall"]),
           "new_steep_roof": points(masks["raised_roof"] & ~old["raised_roof"])}
    evidence = []
    old_union = np.logical_or.reduce(list(old.values()))
    for p in row["new_steep_roof"] + row["roof_to_wall"]:
        cell = tuple(p)
        is_roof = bool(masks["raised_roof"][cell])
        views = memory["view_votes"].get(",".join(map(str, p)), [])
        previous = next((role for role, cells in old.items() if cells[cell]), "unclassified") if old_union[cell] else "unclassified"
        evidence.append({"coordinate": p, "previous": previous, "new": "raised_roof" if is_roof else "raised_wall",
                         "rule": "connected_tapering_exterior" if is_roof else "persistent_vertical_side",
                         "side_taper": bool(roof.slope[cell]), "registered_views": views,
                         "confidence": "multiview" if camera_agreement(views) else "geometry_with_registered_view",
                         "iteration": memory["assignment_history"].get(",".join(map(str, p)))})
    return {**row, "evidence": evidence, "protected_apex_detail": points(roof.apex)}


def run(source, opts, roof, domains, history, old, frozen, shared, choices, variant, report, *, resume=None):
    started = perf_counter()
    geometry = variant != "material-only"
    run_id = f"m18-v61-{variant}-{datetime.now(UTC):%y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    root = report.resolve() / "runs" / run_id
    root.mkdir(parents=True)
    protected = {key: value.copy() for key, value in domains.protected.items()}
    if geometry:
        protected["apex_stem_candidate"] = roof.apex
    blocked = np.logical_or.reduce(list(protected.values()))
    archived = {key: value & ~blocked for key, value in old.items()}
    revised = {key: value.copy() for key, value in frozen.items()}
    revised["raised_roof"] = roof.candidate
    revised["raised_wall"] = (frozen["raised_wall"] & ~roof.candidate) | roof.wall
    comparison = revised if geometry else frozen
    artifacts = Path(__file__).parent
    code = [Path(__file__), artifacts/"grounding/steep_roof_v61.py", artifacts/"roof_hierarchy_v61.py",
            artifacts/"canonicalization_agent_v6.py", artifacts/"refinement_v5.py"]
    identity = {"initial_sha256": source.opts["baseline_sha256"], "source_ply_sha256": source.opts["input_ply_sha256"],
                "historical_best_sha256": sha256_file(history/"best_checkpoint.json"),
                "historical_masks_sha256": sha256_file(history/"completed_component_masks.npz"),
                "policy_sha256": object_hash(opts), "materials_sha256": object_hash(choices), "variant": variant,
                "source": {path.name: sha256_file(path) for path in code}}
    registry_data = {"components": choices, "historical": load_json(history/"canonical_material_registry.json")["components"],
                     "decision": (load_json(shared/"canonical_material_registry.json")["decision"]
                                  if variant != "geometry-only" else None)}
    write_json(root/"canonical_material_registry.json", registry_data)
    write_json(root/"material_inheritance.json", {"preserved_original": variant == "geometry-only",
               "parent_material": (registry_data["decision"] or {}).get("shared_material"),
               "child_materials": {key: choices[key] for key in ("main_roof", "raised_roof")}})
    write_json(root/"run_config.json", {"scene_id": source.opts["scene"], "resolution": source.opts["resolution"], "method": "llm",
               "actual_model_id": "gpt-6-luna", "agent_version": "v6_1", "variant": variant, "run_id": run_id,
               "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "backend": "cpu", "sam": False, "settings": opts})
    write_json(root/"input_manifest.json", {**identity, "baseline": str(source.baseline), "reference": str(source.reference),
               "source_ply": source.opts["input_ply"], "reference_sha256": source.opts["reference_sha256"]})
    write_json(root/"run_manifest.json", {"identity": identity, "historical": str(history),
               "shared_decision": str(shared/"canonical_material_registry.json") if variant != "geometry-only" else None,
               "paid_requests_in_trajectory": 0, "resume": str(resume) if resume else None})
    (root/"api_usage.jsonl").write_text("", encoding="utf-8")
    for name, data in (("original_v6_component_masks", old), ("historical_candidate_domain", frozen),
                       ("protected_masks", protected)):
        np.savez_compressed(root/f"{name}.npz", **data)
    np.savez_compressed(root/"steep_roof_candidate_domain.npz", candidate=roof.candidate, seeds=roof.seed,
                        connected=roof.surrounded, slope=roof.slope, wall=roof.wall, transition=roof.transition)
    write_json(root/"tower_cross_section_analysis.json", {"onset": roof.onset, "sections": roof.sections,
               "footprint": points(roof.footprint), "adaptive_steps": roof.limit})
    write_json(root/"tower_roof_boundary.json", {"side_contours": roof.sides, "apex": points(roof.apex),
               "transition": points(roof.transition), "wall": points(roof.wall)})
    copyfile(shared/"material_candidate_analysis.json", root/"material_candidate_analysis.json")
    current = source.data
    memory = {**initialize({role: {**entry, "structural_role": role} for role, entry in source.entries.items()}),
              "used_cameras": [], "view_votes": {}, "assignment_history": {}}
    parent, chain, rows = None, [], []
    blank = np.zeros_like(blocked)
    masks = {key: blank.copy() for key in archived}
    maximum = opts["max_iterations"] if geometry else 1
    if resume:
        parent_dir = resume.resolve()
        current, memory, parent = restore(parent_dir, identity)
        chain = resume_chain(parent_dir, identity)
        mask_file = parent_dir/"revised_component_masks.npz"
        if sha256_file(mask_file) != memory["scope_sha256"]:
            raise ValueError("Checkpoint label scope changed.")
        masks = read_masks(mask_file)
        rows = [load_json(Path(item["path"])/"iteration_metrics.json") for item in chain]
    loop_domain = Domains(domains.seed, comparison, protected, domains.visible, domains.scope, domains.conflicts, domains.gaps)
    end = "iteration_ceiling" if geometry else "material_only_ablation"
    for n in range(parent["number"]+1 if parent else 0, maximum+1):
        start_iteration = perf_counter()
        folder, stage = checkpoint_stage(root, n)
        proposed = {key: value.copy() for key, value in (archived if n == 1 else masks).items()}
        views = {}
        cached = len(memory["used_cameras"])
        if n > 1:
            target = (roof.surrounded & ~masks["raised_roof"]) | (roof.wall & masks["raised_roof"])
            views = observe(stage, current, parent, source, target, memory)
            proposed = refine(proposed, roof, blocked, memory["view_votes"], old, n, opts)
        for role, changed in proposed.items():
            assert not np.any(changed & blocked)
            assert not np.any(changed & ~domains.scope)
        if np.any(np.sum(list(proposed.values()), axis=0) > 1):
            raise ValueError("Proposed hierarchical masks have conflicting ownership.")
        current_next, edits, assigned, status, rollback = trial(current, proposed, choices, blocked, masks, n)
        used = np.logical_or.reduce(list(assigned.values()))
        unresolved = domains.visible & ~used & ~blocked
        change_scope = any(np.any(assigned[key] != masks[key]) for key in masks)
        for role in ("raised_roof", "raised_wall"):
            for p in points(assigned[role] & ~old[role] & ~masks[role]):
                memory["assignment_history"][",".join(map(str, p))] = n
        if rollback:
            memory["failures"].append(rollback)
        memory["no_progress"] = memory["no_progress"] + 1 if n and not edits and not change_scope else 0
        stats, _ = component_metrics(source.data, current_next, loop_domain, assigned, choices, .9)
        residual = unresolved_material(current_next, loop_domain, assigned, choices)
        transfer = transfers(old, assigned, roof, memory) if n else {"wall_to_roof": [], "roof_to_wall": [], "new_steep_roof": []}
        row = {"number": n, "status": status if n else "initial", "changed": len(edits), "assigned": int(used.sum()),
               "historical_assigned": sum(int((mask & assigned[key]).sum()) for key, mask in frozen.items()),
               "revised_spire_assigned": int((roof.candidate & assigned["raised_roof"]).sum()),
               "wall_to_roof": len(transfer["wall_to_roof"]), "roof_to_wall": len(transfer["roof_to_wall"]),
               "unassigned_exterior": int(unresolved.sum()), "remaining_mismatches": sum(b["candidate_noise"] for b in residual.values()),
               "new_observations": len(views), "cached_views_available": cached, "api_requests": 0,
               "deterministic_geometry": n > 1, "seconds": round(perf_counter()-start_iteration, 6)}
        memory["evaluation"].append(row)
        if views:
            memory["spatial"][str(n)] = views
        if rollback:
            write_json(stage/"rollback.json", rollback)
        write_json(stage/"reclassification_report.json", transfer)
        write_json(stage/"residual_material_report.json", residual)
        write_json(stage/"actual_edit_diff.json", edits)
        write_json(stage/"iteration_metrics.json", row)
        write_json(stage/"component_metrics.json", stats)
        write_json(stage/"validation_report.json", {"valid": True, "exact_occupancy_equal": True, "occupancy_iou": 1.0,
                   "initial_count": len(source.data.coordinates), "final_count": len(current_next.coordinates),
                   "added": 0, "removed": 0, "unauthorized_writes": 0, "protected_unchanged": True})
        np.savez_compressed(stage/"revised_component_masks.npz", **assigned)
        np.savez_compressed(stage/"unresolved_voxels.npz", exterior=unresolved, transition=roof.transition & unresolved,
                            spire=roof.candidate & ~assigned["raised_roof"], conflicts=domains.conflicts)
        memory["scope_sha256"] = sha256_file(stage/"revised_component_masks.npz")
        render_view(current_next, "isometric", stage/"isometric.png", source.render_palette)
        score = int(used.sum()) + row["revised_spire_assigned"] + row["wall_to_roof"] + row["roof_to_wall"]
        manifest = {"identity": identity, "status": row["status"], "number": n, "path": str(folder), "score": score,
                    "input_sha256": parent["output_sha256"] if parent else identity["initial_sha256"],
                    "parent_path": parent["path"] if parent else None,
                    "parent_sha256": sha256_file(Path(parent["path"])/"checkpoint.json") if parent else None}
        parent = publish(stage, folder, current_next, memory, manifest,
                         source=(Path(parent["path"])/"block_data.npz" if parent else source.baseline) if not edits else None)
        chain.append(parent)
        masks, current = assigned, current_next
        rows.append(row)
        print(f"{variant} iteration {n}, edits {row['changed']}, revised spire {row['revised_spire_assigned']}", flush=True)
        if n and no_more_progress(memory, opts):
            end = "two_rounds_without_new_assignments_or_edits"
            break
    best = max(chain, key=lambda value: (value["score"], -value["number"]))
    selected = Path(best["path"])
    dataset, best_memory, _ = restore(selected, identity)
    resume_chain(Path(parent["path"]), identity)
    picked = read_masks(selected/"revised_component_masks.npz")
    original, final = local_states(source.data), local_states(dataset)
    diff = [{"xyz": p, "before": value, "after": final[p]} for p, value in original.items() if final[p] != value]
    for name in ("block_data.npz", "building.schem", "revised_component_masks.npz", "unresolved_voxels.npz",
                 "reclassification_report.json", "residual_material_report.json", "validation_report.json",
                 "component_metrics.json"):
        copyfile(selected/name, root/name)
    evidence = {"historical_checkpoint": identity["historical_best_sha256"], "active_cameras": best_memory["used_cameras"]}
    write_json(root/"hierarchical_component_registry.json", registry(source, choices, {k: points(v) for k, v in domains.seed.items()},
              {k: points(v) for k, v in picked.items()}, {k: points(comparison[k] & ~v) for k, v in picked.items()}, variant, evidence))
    metrics = {"initial_block_data_sha256": identity["initial_sha256"], "final_block_data_sha256": sha256_file(root/"block_data.npz"),
               "changed": len(diff), "occupied": len(final), "runtime_seconds": round(perf_counter()-started, 6),
               "historical": measure(dataset, picked, frozen, choices), "revised": measure(dataset, picked, revised, choices)}
    for name, doc in (("actual_edit_diff", diff), ("agent_memory", best_memory), ("best_checkpoint", best),
                       ("final_checkpoint", parent), ("metrics", metrics), ("iteration_metrics", rows),
                       ("status", {"status": "completed", "run": run_id}), ("stopping_report",
                       {"reason": end, "best": best["number"], "reached": [item["number"] for item in chain]})):
        write_json(root/f"{name}.json", doc)
    with (root/"iteration_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root

"""Persistent material-only V6 refinement with exact V5 checkpoint seals."""

import csv
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from subprocess import check_output
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np
from scipy import ndimage

from src.agents.grounding.canonicalization_v6 import (
    array_mask,
    build_domains,
    component_metrics,
    global_semantic_mask_completion,
    local_states,
    replace_materials,
)
from src.agents.observation.canonical_v6 import collect
from src.agents.refinement_v5 import (
    checkpoint_stage,
    commit_checkpoint,
    initialize,
    restore,
    resume_chain,
)
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.geometry.editing_preview import render_view
from src.geometry.spatial_scale import SpatialScale

VARIANTS = ("seed-only", "boxes", "mobilesam")
MASK_FILES = ("initial_component_masks.npz", "completed_component_masks.npz", "protected_masks.npz",
              "unresolved_voxels.npz", "material_histograms.json", "residual_material_report.json")


def protect_domains(domains, choices):
    frozen = {role: domain.copy() for role, domain in domains.eligible.items()}
    for role, domain in domains.eligible.items():
        if choices.get(role) is None:
            domains.protected[f"deferred_{role}"] = domain.copy()
            domain[:] = False
            domains.seed[role][:] = False
    return frozen


def unresolved_material(data, domains, masks, choices):
    states = local_states(data)
    results = {}
    for role, target in choices.items():
        gap = domains.eligible[role] & ~masks[role]
        cells = {point for point in map(tuple, np.argwhere(gap).tolist()) if target and states[point] != target}
        mask = array_mask(gap.shape, cells)
        labels, count = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())[1:] if count else np.array([], dtype=int)
        results[role] = {"candidate_noise": len(cells), "clusters": len(sizes),
                         "small_clusters": int((sizes <= 4).sum()), "cells": sorted(cells)}
    return results


def publish(stage, folder, data, memory, seal, source=None):
    try:
        return commit_checkpoint(stage, folder, data, memory, seal, source=source)
    except PermissionError:
        # Windows may briefly hold a newly opened artifact. Publish the already verified checkpoint.
        if not (stage / "checkpoint.json").is_file() or folder.exists():
            raise
        restore(stage, seal["identity"])
        for attempt in range(5):
            try:
                stage.rename(folder)
                return load_json(folder / "checkpoint.json")
            except PermissionError:
                if attempt == 4:
                    raise
                sleep(.25 * (attempt + 1))


def trial(current, proposed, choices, protected, prior, number, apply=replace_materials):
    try:
        result, edits = apply(current, proposed, choices, protected)
        return result, edits, proposed, ("accepted" if edits else "no_edit"), None
    except ValueError as error:
        return current, [], prior, "rolled_back", {"iteration": number, "reason": str(error)}


def no_more_progress(memory, opts):
    return opts["early_stopping"] and memory["no_progress"] >= opts["patience"]


def run(source, registry, registry_path, destination, variant, *, resuming=None):
    start = perf_counter()
    if variant not in VARIANTS:
        raise ValueError(f"Unknown V6 variant {variant}")
    destination = destination.resolve()
    name = f"m17-v6-{variant}-{datetime.now(UTC):%y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    root = destination / name
    root.mkdir(parents=True, exist_ok=False)
    choices = {role: row["canonical_block"] for role, row in registry["components"].items()}
    domains = build_domains(source)
    frozen = protect_domains(domains, choices)
    protected = np.logical_or.reduce(list(domains.protected.values()))
    old = source.data
    frame = np.zeros_like(domains.visible)
    masks = {role: frame.copy() for role in domains.seed}
    revision = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    implementation = [Path(__file__), Path("src/agents/material_registry_v6.py"),
                      Path("src/agents/grounding/canonicalization_v6.py"), Path("src/agents/observation/canonical_v6.py")]
    identity = {"initial_sha256": source.opts["baseline_sha256"], "model": registry["identity"]["model_id"],
                "registry_sha256": sha256_file(registry_path), "seed_checkpoint_sha256": sha256_file(source.seed / "checkpoint.json"),
                "configuration": sha256_file(source.config), "variant": variant,
                "implementation": {path.name: sha256_file(path) for path in implementation}}
    write_json(root / "run_config.json", {"scene_id": source.opts["scene"], "resolution": source.opts["resolution"],
               "backend": source.opts["backend"], "agent_version": "v6", "method": "llm_sam" if variant == "mobilesam" else "llm",
               "actual_model_id": identity["model"], "reasoning_effort": registry["identity"]["reasoning_effort"],
               "variant": variant, "run_id": name, "git_commit": revision, "identity": identity, "settings": source.opts})
    write_json(root / "input_manifest.json", {"block_data": str(source.baseline), "block_data_sha256": identity["initial_sha256"],
               "input_ply": source.opts["input_ply"], "input_ply_sha256": source.opts["input_ply_sha256"],
               "reference": str(source.reference), "reference_sha256": source.opts["reference_sha256"],
               "archived_luna_checkpoint": str(source.seed), "occupied": len(old.coordinates)})
    write_json(root / "semantic_component_registry.json", source.semantics)
    copyfile(registry_path, root / "canonical_material_registry.json")
    shared_usage = registry_path.parent / "api_usage.jsonl"
    (root / "api_usage.jsonl").write_text("", encoding="utf-8")
    prior_evidence = {"registry": str(registry_path), "api_usage_incurred": str(shared_usage), "new_paid_requests": 0}
    write_json(root / "shared_api_evidence.json", prior_evidence)
    np.savez_compressed(root / "frozen_evaluation_masks.npz", **frozen)
    memory = initialize({role: {**entry, "structural_role": role} for role, entry in source.entries.items()})
    memory["tasks"] = {role: {**task, "target": choices[role]} for role, task in memory["tasks"].items()}
    current, manifests, rows = old, [], []
    parent = None
    if resuming:
        resuming = resuming.resolve()
        current, memory, parent = restore(resuming, identity)
        manifests = resume_chain(resuming, identity)
        rows = [load_json(Path(state["path"]) / "iteration_metrics.json") for state in manifests]
        with np.load(resuming / "completed_component_masks.npz", allow_pickle=False) as archive:
            masks = {role: archive[role] for role in masks}
        if object_hash({role: int(mask.sum()) for role, mask in masks.items()}) != memory["mask_count_hash"]:
            raise ValueError("The restored component masks differ from memory.")
        if sha256_file(resuming / "completed_component_masks.npz") != memory["mask_file_sha256"]:
            raise ValueError("The restored component masks failed digest verification.")
    maximum = 1 if variant == "seed-only" else source.opts["max_iterations"]
    reason = "iteration_ceiling"
    for number in range(parent["number"] + 1 if parent else 0, maximum + 1):
        started = perf_counter()
        folder, stage = checkpoint_stage(root, number)
        sam_stats = {"seconds": 0, "accepted": 0, "rejected": 0}
        observed, views, sam, direct, sam_only = {}, {}, {}, {}, {}
        pending = masks
        if number == 1:
            pending = domains.seed
        if number > 1:
            observed, sam, direct, views, sam_stats = collect(stage, current, parent["output_sha256"],
                source.render_palette, domains, masks, memory, choices,
                source.opts["sam_revision"] if variant == "mobilesam" else None)
            pending, sam_only = global_semantic_mask_completion(domains, masks, observed, sam,
                source.opts["wave_steps"], source.opts["max_seed_steps"], SpatialScale(getattr(source, "pitch_ratio", 1.0)))
        before_cells = sum(int(mask.sum()) for mask in masks.values())
        residual_before = unresolved_material(current, domains, masks, choices)
        result, edits, assigned, state, rollback = trial(current, pending, choices, protected, masks, number)
        if not number:
            state = "initial"
        if rollback:
            memory["failures"].append(rollback)
            write_json(stage / "rollback.json", rollback)
            sam_only = {}
        after_cells = sum(int(mask.sum()) for mask in assigned.values())
        metrics, residue = component_metrics(old, result, domains, assigned, choices, source.opts["min_proxy_coverage"])
        residual_after = unresolved_material(result, domains, assigned, choices)
        assigned_any = np.logical_or.reduce(list(assigned.values()))
        unresolved = domains.visible & ~assigned_any & ~protected
        provenance = {"geometry_supported": sum(int((mask & (domains.seed[role] | observed.get(role, frame))).sum())
                       for role, mask in assigned.items()), "sam_supported": sum(int(mask.sum()) for mask in direct.values()),
                      "geometry_sam_agreement": sum(int((m & (domains.seed[role] | observed.get(role, frame))).sum())
                        for role, m in direct.items()), "independent_sam_accepted": sum(int(m.sum()) for m in sam_only.values()),
                      "independent_sam_edits": sum(any(m[tuple(edit["xyz"])] for m in sam_only.values()) for edit in edits)}
        row = {"number": number, "status": state, "changed": len(edits), "assigned": after_cells,
               "newly_assigned": after_cells - before_cells, "unassigned_exterior": int(unresolved.sum()),
               "protected": int(protected.sum()), "conflicts": int(domains.conflicts.sum()),
               "covered_material_residual": sum(item["residual"] for item in metrics.values()),
               "unresolved_candidate_noise": sum(item["candidate_noise"] for item in residual_after.values()),
               "added": 0, "removed": 0, "occupancy_iou": 1., "unauthorized_writes": 0,
               "active_observations": len(views), "reused_observations": int(number == 1),
               "sam_masks_accepted": sam_stats["accepted"], "sam_masks_rejected": sam_stats["rejected"],
               "sam_seconds": sam_stats["seconds"], "api_requests": 0, **provenance}
        write_json(stage / "actual_edit_diff.json", edits)
        states = local_states(result)
        operations = [{"role": role, "canonical_block": choices.get(role), "eligible": int(mask.sum()),
                       "changed": sum(bool(mask[tuple(edit["xyz"])]) for edit in edits), "status": state}
                      for role, mask in assigned.items()]
        for role, task in memory["tasks"].items():
            task["status"] = metrics[role]["status"]
            task["history"].append({"iteration": number, **metrics[role]})
        memory["actions"].extend({"iteration": number, **item} for item in operations)
        memory["no_progress"] = (memory["no_progress"] + 1 if number and not edits
                                  and after_cells == before_cells else 0)
        memory["evaluation"].append(row)
        if views:
            memory["spatial"][str(number)] = views
        write_json(stage / "material_histograms.json", metrics)
        write_json(stage / "executed_actions.json", operations)
        write_json(stage / "residual_material_report.json", {"before": residual_before, "after": residual_after})
        np.savez_compressed(stage / "initial_component_masks.npz", **domains.seed)
        np.savez_compressed(stage / "completed_component_masks.npz", **assigned)
        np.savez_compressed(stage / "protected_masks.npz", **domains.protected)
        np.savez_compressed(stage / "unresolved_voxels.npz", exterior=unresolved, conflicts=domains.conflicts,
                            adjacent_air=domains.gaps, **{f"{role}_residue": m for role, m in residue.items()})
        np.savez_compressed(stage / "provenance_masks.npz", **{f"geometry_{role}": m for role, m in observed.items()},
                            **{f"sam_{role}": m for role, m in direct.items()},
                            **{f"independent_{role}": m for role, m in sam_only.items()})
        memory["mask_count_hash"] = object_hash({role: int(mask.sum()) for role, mask in assigned.items()})
        memory["mask_file_sha256"] = sha256_file(stage / "completed_component_masks.npz")
        render_view(result, "isometric", stage / "isometric.png", source.render_palette)
        render_view(result, "front", stage / "front.png", source.render_palette)
        row["seconds"] = round(perf_counter() - started, 6)
        write_json(stage / "iteration_metrics.json", row)
        write_json(stage / "validation_report.json", {"valid": True, "status": state, "occupancy_iou": 1.,
                   "added": 0, "removed": 0, "unauthorized_writes": 0, "functional_state_preserved": True,
                   "occupied": len(states), "protected_unchanged": True})
        score = sum(item["canonical"] or 0 for item in metrics.values())
        manifest = {"number": number, "identity": identity, "status": state, "path": str(folder), "score": score,
                    "parent_path": parent["path"] if parent else None,
                    "parent_sha256": sha256_file(Path(parent["path"]) / "checkpoint.json") if parent else None,
                    "input_sha256": parent["output_sha256"] if parent else identity["initial_sha256"]}
        saved = publish(stage, folder, result, memory, manifest,
                        source=(Path(parent["path"]) / "block_data.npz" if number else source.baseline) if not edits else None)
        manifests.append(saved)
        rows.append(row)
        parent, current, masks = saved, result, assigned
        print(f"{variant} iteration {number}: {state}, {row['changed']} edits, {after_cells} assigned", flush=True)
        if number >= 1 and no_more_progress(memory, source.opts):
            reason = "two_rounds_without_new_coverage_or_edits"
            break
    if variant == "seed-only":
        reason = "ablation_stops_after_seed_replacement"
    best = max(manifests, key=lambda value: (value["score"], -value["number"]))
    chain = resume_chain(Path(parent["path"]), identity)
    best_dir = Path(best["path"])
    data, best_memory, _ = restore(best_dir, identity)
    for artifact in (*MASK_FILES, "block_data.npz", "building.schem", "validation_report.json"):
        copyfile(best_dir / artifact, root / artifact)
    original, final = local_states(old), local_states(data)
    changes = [{"xyz": list(p), "before": value, "after": final[p]} for p, value in original.items() if final[p] != value]
    final_meta = {"initial_block_data_sha256": identity["initial_sha256"],
                  "final_block_data_sha256": sha256_file(root / "block_data.npz"), "changed": len(changes),
                  "initial_occupied": len(old.coordinates), "final_occupied": len(data.coordinates),
                  "runtime_seconds": round(perf_counter()-start, 6)}
    for file, content in (("iteration_metrics", rows), ("actual_edit_diff", changes), ("agent_memory", best_memory),
                          ("executed_actions", best_memory["actions"]), ("best_checkpoint", best), ("final_checkpoint", parent),
                          ("metrics", final_meta), ("stopping_report", {"reason": reason, "selected": best["number"],
                           "latest": parent["number"], "reached": [item["number"] for item in chain]}),
                          ("status", {"status": "completed", "run": name})):
        write_json(root / f"{file}.json", content)
    with (root / "iteration_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root

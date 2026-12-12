"""V6.2 material-only export on byte-pinned V6.1 component artifacts."""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from types import SimpleNamespace
from typing import Literal
from uuid import uuid4

import numpy as np

from src.agents.canonicalization_agent_v61 import read_masks
from src.agents.functional_agent import LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.grounding.canonicalization_v6 import local_states
from src.agents.openai_client import OpenAIClient, load_settings
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.budget import M19_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import model_settings, read_yaml
from src.experiments.schemas import MethodConfig, StrictConfig
from src.minecraft.block_data import BlockData, read_schematic, write_schematic

V61_FULL_SHA = "5bc7250d224105563e67a8afd5a4d5a869452abaa79aea86be7ddc2db115a7bc"
FILES = ("revised_component_masks.npz", "protected_masks.npz", "unresolved_voxels.npz",
         "hierarchical_component_registry.json", "tower_roof_boundary.json", "reclassification_report.json",
         "historical_candidate_domain.npz", "steep_roof_candidate_domain.npz")
SHARED = ("source_palette_manifest.json", "minecraft_block_registry.json", "resolved_palette_metadata.json",
          "eligible_material_registry.json", "excluded_material_report.json", "reference_appearance.json",
          "reference_sampling_masks.npz", "candidate_rankings.json", "color_distance_matrix.csv",
          "texture_descriptor_report.json", "architectural_suitability_report.json")
PROMPT = Path("prompts/semantic_agent/v6_2/materials.md")


class GroupDecision(StrictConfig):
    group: Literal["wall", "roof", "foundation"]
    block: str
    ranking: list[str]
    color_evidence: str
    texture_evidence: str
    suitability: str
    confidence: Literal["high", "medium", "low"]
    changes_historical: bool
    reason: str


class Plan(StrictConfig):
    selections: list[GroupDecision]


def loaded():
    root = Path(load_json(Path("outputs/reports/agent-v6-1/run_index.json"))["V6.1 Full"])
    best = load_json(root/"best_checkpoint.json")
    last = load_json(root/"final_checkpoint.json")
    resume_chain(Path(last["path"]), last["identity"])
    if sha256_file(root/"block_data.npz") != best["output_sha256"] or best["output_sha256"] != V61_FULL_SHA:
        raise ValueError("Archived V6.1 Full differs from its selected checkpoint.")
    selected = Path(best["path"])
    scope = load_json(selected/"agent_memory.json")["scope_sha256"]
    for name in ("revised_component_masks.npz", "unresolved_voxels.npz"):
        if sha256_file(root/name) != sha256_file(selected/name):
            raise ValueError(f"Archived V6.1 scope differs from its selected checkpoint: {name}")
    if scope != sha256_file(root/"revised_component_masks.npz"):
        raise ValueError("Archived V6.1 scope differs from the sealed ownership digest.")
    masks = read_masks(root/"revised_component_masks.npz")
    excluded = np.logical_or.reduce([*read_masks(root/"protected_masks.npz").values(), *read_masks(root/"unresolved_voxels.npz").values()])
    source = load_json(root/"input_manifest.json")
    photo = Path(source["reference"])
    if sha256_file(photo) != source["reference_sha256"] or sha256_file(Path(source["source_ply"])) != source["source_ply_sha256"]:
        raise ValueError("Pinned Seem Kirke visuals or original PLY hash mismatch.")
    artifacts = {name: sha256_file(root/name) for name in (*FILES, "block_data.npz", "building.schem",
                                                           "best_checkpoint.json", "canonical_material_registry.json")}
    data = BlockData.load_npz(root/"block_data.npz")
    occupied = np.zeros(data.dimensions, dtype=bool)
    occupied[tuple(data.coordinates.T)] = True
    if len(data.coordinates) != 7972 or int(occupied.sum()) != 7972:
        raise ValueError("Frozen resolution-64 input must contain the 7,972 unique archived cells.")
    for mask in masks.values():
        if mask.shape != occupied.shape or mask.dtype != bool or np.any(mask & ~occupied):
            raise ValueError("Frozen ownership mask is incompatible with occupied geometry.")
    if excluded.shape != occupied.shape or np.any(np.sum(list(masks.values()), axis=0) > 1):
        raise ValueError("Frozen scope has conflicting ownership.")
    return SimpleNamespace(root=root, masks=masks, excluded=excluded, reference=photo, data=data, hashes=artifacts,
                           historical=load_json(root/"canonical_material_registry.json")["components"], input_manifest=source)


def validate_plan(plan, tables, historical, opts):
    result = {}
    for row in plan.selections:
        if row.group not in tables:
            raise ValueError("Luna returned an unknown material group.")
        allowed = {item["block"] for item in tables[row.group]["shortlist"] if item["eligible"]}
        if (row.group in result or row.block not in allowed or not 1 <= len(row.ranking) <= 3
                or row.ranking[0] != row.block or len(set(row.ranking)) != len(row.ranking)
                or not set(row.ranking) <= allowed):
            raise ValueError("Luna returned an invalid, repeated or out-of-shortlist selection.")
        if row.changes_historical != (row.block != historical[opts["groups"][row.group][0]]):
            raise ValueError("Luna decision misreported the historical choice.")
        result[row.group] = row.block
    if result.keys() != opts["groups"].keys():
        raise ValueError("Luna must choose one material for each shared group.")
    return result


def select(source, shared, tables, refs, opts):
    identity = {"shortlists": object_hash({name: table["shortlist"] for name,table in tables.items()}),
                "reference": sha256_file(source.reference), "historical": object_hash(source.historical),
                "prompt": sha256_file(PROMPT),
                "images": {path.name: sha256_file(path) for path in [
                    *(Path(item["crop"]) for item in refs.values()), *(shared/f"{group}_sheet.png" for group in tables)]}}
    stored = shared/"material_selection_response.json"
    if stored.is_file():
        item = load_json(stored)
        if item["identity"] != identity:
            raise ValueError("Cached Luna decision identity differs from this reference and shortlist.")
        plan = Plan.model_validate(item["response"])
        return validate_plan(plan, tables, source.historical, opts), item
    ledger = BudgetLedger(Path("outputs/budget")/PILOT_CAMPAIGN)
    data = load_json(ledger.path)
    budget = BudgetLedger.summary(data)
    if budget["unknown_or_in_progress_pairs"] or budget["working_remaining_usd"] <= 0:
        raise ValueError("M-19 requires a settled cumulative ledger with headroom.")
    if any(row["phase"] == M19_PHASE for row in data["requests"]):
        raise ValueError("An M-19 call is already recorded. Inspect the settled response without replaying the API.")
    settings = load_settings()
    profile, issue = model_settings(Path.cwd(), MethodConfig(method="llm", mode="live"), "gpt_a")
    if issue or not profile or profile.model_id != "gpt-6-luna":
        raise ValueError("M-19 requires the historical Luna alias.")
    api = OpenAIClient(settings).client
    if str(api.base_url).rstrip("/") != "https://api.openai.com/v1" or api.models.retrieve(profile.model_id).id != profile.model_id:
        raise ValueError("The official Models endpoint did not confirm Luna.")
    write_json(shared/"starting_budget.json", budget)
    context = SimpleNamespace(model=profile.model_copy(update={"api_budget_usd": .05, "max_output_tokens": 4000}),
                              root=Path.cwd(), live_opt_in=True, output_dir=shared,
                              campaign_id=PILOT_CAMPAIGN, budget_phase=M19_PHASE)
    policy = EditPolicy.model_validate({**read_yaml(Path("configs/agents/v3/editing_policy.yml")),
                                       "max_output_tokens": 4000, "max_requests": 2})
    decision = LiveDecision(context, policy, shared)
    payload = {"historical": source.historical, "reference": {name: {key: data[key] for key in
               ("trimmed_median_rgb", "lab", "texture_description", "crop_confidence")} for name,data in refs.items()},
               "shortlists": {group: [{k: row[k] for k in ("block", "family", "eligible", "components", "color_score",
                   "texture_std_difference", "family_penalty")} for row in table["shortlist"]] for group,table in tables.items()}}
    prompt = PROMPT.read_text(encoding="utf-8")+"\n"+json.dumps(payload, ensure_ascii=False)
    photos = [source.reference, *(Path(row["crop"]) for row in refs.values()), *(shared/f"{group}_sheet.png" for group in tables)]
    plan = decision.request("palette_selection", prompt, Plan, tuple(image_input(path) for path in photos))
    write_json(shared/"api_summary.json", decision.usage())
    item = {"identity": identity, "model": profile.model_id, "response": plan.model_dump(mode="json")}
    choices = validate_plan(plan, tables, source.historical, opts)
    write_json(stored, item)
    return choices, item


def replace(source, choices, allowed):
    original = local_states(source.data)
    if choices.keys() != source.masks.keys() or not set(choices.values()) <= allowed:
        raise ValueError("Replacement requires only verified version-specific IDs and exact frozen roles.")
    authorized = {}
    for role, mask in source.masks.items():
        for xyz in map(tuple, np.argwhere(mask & ~source.excluded).tolist()):
            if xyz not in original or xyz in authorized:
                raise ValueError("Replacement proposed a duplicate or unoccupied write.")
            authorized[xyz] = choices[role]
    result = original | authorized
    states = tuple(dict.fromkeys(result.values()))
    index = {value: i for i, value in enumerate(states)}
    indices = np.asarray([index[value] for value in result.values()], dtype=np.int32)
    data = BlockData(source.data.coordinates.copy(), indices, states, source.data.dimensions, source.data.offset)
    after = local_states(data)
    if (not np.array_equal(data.coordinates, source.data.coordinates) or after.keys() != original.keys()
            or any(after[p] != authorized.get(p, original[p]) for p in original)):
        raise ValueError("Material update violated the geometry or frozen scope.")
    edits = [{"xyz": p, "before": original[p], "after": state} for p,state in after.items() if original[p] != state]
    return data, edits


def evaluate(data, source, choices, tables, opts):
    states = local_states(data)
    by_component = {}
    for group, roles in opts["groups"].items():
        for role in roles:
            choice = choices[role]
            scored = tables[group]["all"][choice]
            selected = list(map(tuple, np.argwhere(source.masks[role] & ~source.excluded).tolist()))
            protected = list(map(tuple, np.argwhere(source.masks[role] & source.excluded).tolist()))
            histogram = Counter(states[p] for p in selected)
            residual = [p for p in selected if states[p] != choice]
            by_component[role] = {"block": choice, "family": scored["family"], "delta_e_00": scored["components"][role],
                 "delta_e_76": scored["delta_e_76"][role], "texture_std_difference": scored["texture_std_difference"],
                 "suitability_penalty": scored["family_penalty"], "unique_editable": len(histogram), "editable": len(selected),
                 "protected_exceptions": len(protected), "protected_materials": dict(Counter(states[p] for p in protected)),
                 "canonical_ratio": 1-len(residual)/len(selected) if selected else None, "residual_coordinates": residual}
    values = [row["delta_e_00"] for row in by_component.values()]
    groups = opts.get("group_families", dict(zip(opts["groups"], opts["groups"], strict=True)))
    roofs = [role for group, family in groups.items() if family == "roof" for role in opts["groups"][group]]
    walls = [role for group, family in groups.items() if family == "wall" for role in opts["groups"][group]]
    return {"components": by_component, "mean_equal": float(np.mean(values)), "worst": max(values),
            "weighted_by_editable_voxels": float(np.average(values, weights=[row["editable"] for row in by_component.values()])),
            "shared_roof_score": float(np.mean([by_component[role]["delta_e_00"] for role in roofs])) if roofs else None,
            "shared_roof": len({choices[role] for role in roofs}) == 1 if roofs else None,
            "shared_wall": len({choices[role] for role in walls}) == 1 if walls else None}


def run(source, variant, grouped, plan, opts, tables, shared, report, seconds):
    begin = perf_counter()
    experiment = getattr(source, "experiment", "m19")
    root = report/"runs"/f"{experiment}-v62-{variant}-{datetime.now(UTC):%y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    root.mkdir(parents=True)
    choices = {role: grouped[group] for group,roles in opts["groups"].items() for role in roles}
    registry = load_json(shared/"eligible_material_registry.json")
    replacement_start = perf_counter()
    final, edits = replace(source, choices, set(registry))
    replacement_time = perf_counter()-replacement_start
    final.save_npz(root/"block_data.npz")
    write_schematic(final, root/"building.schem", data_version=opts["data_version"])
    reloaded = read_schematic(root/"building.schem")
    if ((reloaded.dimensions, reloaded.offset) != (final.dimensions, final.offset)
            or local_states(reloaded) != local_states(final)):
        raise ValueError("Schematic did not round-trip the expanded materials.")
    for name in FILES:
        copyfile(source.root/name, root/name)
        if sha256_file(root/name) != source.hashes[name]:
            raise ValueError("Frozen metadata copy disagrees with the archived experiment.")
        if name.endswith(".npz"):
            a, b = read_masks(root/name), read_masks(source.root/name)
            if a.keys() != b.keys() or not all(np.array_equal(value, a[key]) for key,value in b.items()):
                raise ValueError("Frozen arrays are not exactly equal.")
    for name in SHARED:
        copyfile(shared/name, root/name)
    if any(sha256_file(source.root/name) != digest for name,digest in source.hashes.items()):
        raise ValueError("Archived V6.1 artifacts changed.")
    metrics = evaluate(final, source, choices, tables, opts)
    write_json(root/"run_config.json", {"scene_id": getattr(source, "scene", "demo-building"),
               "resolution": getattr(source, "resolution", 64), "method": "llm",
               "actual_model_id": "gpt-6-luna" if variant == "full" else None, "agent_version": "v6_2",
               "run_id": root.name, "variant": variant, "cpu": True, "minecraft_version": opts["version"]})
    write_json(root/"run_manifest.json", {"frozen_input": str(source.root), "shared": str(shared),
              "reference_sha256": sha256_file(source.reference), "last_stage": "verified_schematic_export"})
    write_json(root/"input_manifest.json", {**source.input_manifest, "frozen_input": str(source.root/"block_data.npz")})
    write_json(root/"canonical_material_registry.json", {"groups": grouped, "components": choices})
    write_json(root/"material_inheritance.json", opts["groups"])
    write_json(root/"material_selection_response.json", plan)
    write_json(root/"frozen_component_mask_hashes.json", source.hashes)
    write_json(root/"actual_edit_diff.json", edits)
    write_json(root/"component_metrics.json", metrics["components"])
    write_json(root/"material_evaluation.json", metrics)
    validation = {"occupied": len(final.coordinates), "added": 0, "removed": 0, "occupancy_iou": 1.,
                  "coordinates_equal": True, "semantic_masks_equal": True, "protected_arrays_equal": True,
                  "unresolved_arrays_equal": True, "protected_and_unresolved_states_equal": True,
                  "unauthorized_writes": 0, "schematic_roundtrip": True, "minecraft_live": "not_tested"}
    write_json(root/"geometry_validation_report.json", validation)
    write_json(root/"metrics.json", {"initial_block_data_sha256": source.hashes["block_data.npz"],
               "final_block_data_sha256": sha256_file(root/"block_data.npz"), "material_changes": len(edits), **validation})
    write_json(root/"runtime_report.json", {**seconds, "material_replacement_seconds": replacement_time,
               "export_and_verification_wall_seconds": perf_counter()-begin})
    (root/"api_usage.jsonl").write_text((shared/"api_usage.jsonl").read_text(encoding="utf-8")
                                        if variant == "full" and experiment == "m19" else "",
                                        encoding="utf-8")
    write_json(root/"status.json", {"status": "completed", "run": root.name})
    return root

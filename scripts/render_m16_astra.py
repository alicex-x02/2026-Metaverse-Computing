"""Compare sealed Astra checkpoints with historical Luna V5 artifacts."""

import argparse
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.prepare_m16_astra import BASELINE, BASELINE_SHA, REPORT
from scripts.render_agent_v4 import text_card
from scripts.render_agent_v5 import load_run, plt
from src.agents.functional_tools import EditPolicy, FunctionalEditor
from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.grounding.component_assembly import Assembly
from src.agents.iterative_semantic_agent import audit_quality
from src.agents.semantic_v4 import material_candidates
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import M16_PHASES, BudgetLedger
from src.experiments.registry import read_yaml
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.interior import virtual_interior_mask


def common_targets(initial, palette, entries):
    interior = virtual_interior_mask(initial)
    patches = surface_candidates(initial, palette, interior)
    policy = EditPolicy.model_validate(read_yaml(Path("configs/agents/v3/editing_policy.yml")))
    assembly = Assembly(FunctionalEditor(initial, patches, policy, {}, {}))
    return {role: (group.accepted, next((material_candidates(entry, palette)
             for entry in entries.values() if entry["structural_role"] == role and material_candidates(entry, palette)), []))
            for role, group in assembly.groups.items()}


def describe_iteration(folder, row, panels, label, tiles):
    number = row["number"]
    entries = load_json(folder / "component_registry.json")
    states = load_json(folder / "task_registry.json")
    eval_result = load_json(folder / "evaluation.json")
    actions = load_json(folder / "executed_actions.json")
    delta = load_json(folder / "actual_edit_diff.json")
    view_index = load_json(folder / "observation_index.json")
    records = load_json(folder / "grounding_results.json").get("records", {})
    localization = load_json(folder / "localization.json") if (folder / "localization.json").exists() else {}
    predictions = {box["observation_id"]: box for box in localization.get("locations", [])}
    used = Counter()
    accepted_masks = rejected_masks = 0
    diagnoses = []
    for oid, view in view_index.items():
        entry = entries[view["target"]]
        record = records.get(oid, {})
        used[(view["view"], tuple(view["transform"]["bounds"]))] += 1
        rgb = folder / "observations/renders" / f"{oid}.png"
        annotated = rgb
        box = predictions.get(oid)
        if box and 0 <= box["box"][0] < box["box"][2] <= 1 and 0 <= box["box"][1] < box["box"][3] <= 1:
            annotated = tiles / f"{label}_{number}_{oid}.png"
            with Image.open(rgb) as image:
                draw = ImageDraw.Draw(image)
                draw.rectangle([int(value * size) for value, size in zip(
                    box["box"], [image.width, image.height] * 2, strict=True)], outline="#e53d5a", width=3)
                image.save(annotated)
        status = record.get("rejected") or ("registered box" if record.get("prompt") else "model_unresolved")
        title = f"{label} r{number} | {entry['name']} | {view['view']}"
        panels["active_view_comparison"].append((title, rgb))
        panels["localization_comparison"].append((f"{title} | {status}", annotated))
        for mask in record.get("sam_attempts", []):
            accepted_masks += bool(mask["accepted"])
            rejected_masks += not mask["accepted"]
            panels["sam_mask_comparison"].append((
                f"{title} | {'accepted' if mask['accepted'] else mask['reason']}",
                folder / "observations" / mask["path"]))
        opening = record.get("opening") or {}
        if entry["semantic_type"] in {"window", "door"}:
            cause = opening.get("reason") or status
            panels["window_door_grounding"].append((f"{title} | {cause}", annotated))
            diagnoses.append({"instance": view["target"], "name": entry["name"], "category": entry["semantic_type"],
                              "view": view["view"], "observation": oid, "stage": cause, "opening": {
                                  key: value for key, value in opening.items() if key != "cells"},
                              "prediction": predictions.get(oid), "sam_status": record.get("sam_status")})
    independent_voxels = len({tuple(cell) for fused in load_json(folder / "grounding_results.json").get("fused", {}).values()
                             for cell in fused.get("sam_only_accepted", [])})
    check = eval_result["functional_blocks"]
    return {**row, "added": sum(cell["before"] is None for cell in delta),
            "removed": sum(cell["after"] is None for cell in delta),
            "completed": [k for k, v in states.items() if v["status"] == "completed"],
            "unresolved": [k for k, v in states.items() if v["status"] != "completed"],
            "localized_boxes": len(predictions), "operational_boxes": sum(bool(item.get("prompt")) for item in records.values()),
            "rejected_boxes": [item["rejected"] for item in records.values() if "rejected" in item],
            "incorrect_boxes_ground_truth": None, "confirmed_opening_boxes": sum(
                bool((item.get("opening") or {}).get("verified")) for item in records.values()),
            "observations": view_index, "identical_view_crops_within_iteration": sum(n - 1 for n in used.values()),
            "sam_masks_accepted": accepted_masks, "sam_masks_rejected": rejected_masks,
            "independent_sam_voxels": independent_voxels, "windows": check["valid_window_region_count"],
            "doors": check["valid_door_count"], "opening_attempts": diagnoses, "interior": eval_result.get("interior_action"),
            "validation": load_json(folder / "validation_report.json"),
            "action_statuses": dict(Counter(item["status"] for item in actions))}


def analyze(paths, output):
    output.mkdir(parents=True, exist_ok=True)
    tiles = output / "tiles"
    tiles.mkdir(exist_ok=True)
    runs = {name: load_run(path) for name, path in paths.items()}
    initial = BlockData.load_npz(BASELINE)
    original = initial.to_mock_world().blocks
    assert sha256_file(BASELINE) == BASELINE_SHA and len(original) == 7972
    palette = load_json(BASELINE.with_name("conversion_report.json"))["palette"]["rgb"]
    reference = Path("data/reconstruction/incoming/demo-building/reference_images/seem_reference.webp")
    historical = load_json(runs["Luna Boxes"]["lineage"][0] / "component_registry.json")
    targets = common_targets(initial, palette, historical)
    panels = {name: [] for name in ("model_comparison", "refinement_trajectory", "localization_comparison",
                                     "window_door_grounding", "active_view_comparison", "sam_mask_comparison",
                                     "actual_edit_diff")}
    for angle in ("isometric", "front"):
        dest = tiles / f"baseline_{angle}.png"
        render_view(initial, angle, dest, palette)
        panels["model_comparison"].append((f"Baseline | {angle}", dest))
    panels["model_comparison"].insert(0, ("Publisher | unregistered camera", reference))
    panels["window_door_grounding"].append(("Publisher | facade, entrance and tower context", reference))
    summary, deployment = {}, []
    for label, run in runs.items():
        path = run["path"]
        assert run["best"]["identity"]["initial_sha256"] == BASELINE_SHA
        final = path / "final"
        selected = BlockData.load_npz(final / "block_data.npz")
        blocks = selected.to_mock_world().blocks
        assert read_schematic(final / "building.schem").to_mock_world().blocks == blocks
        metrics = []
        for row in run["iterations"]:
            folder = run["lineage"][row["number"]]
            every = describe_iteration(folder, row, panels, label, tiles)
            snapshot = BlockData.load_npz(folder / "block_data.npz").to_mock_world().blocks
            every["common_proxy"] = audit_quality(snapshot, targets, original, palette)["score"]
            metrics.append(every)
            for camera in ("isometric", "front"):
                panels["refinement_trajectory"].append((f"{label} | r{row['number']} | {camera}", folder / f"{camera}.png"))
        for camera in ("isometric", "front"):
            tile = tiles / f"{label}_{camera}.png"
            render_view(selected, camera, tile, palette)
            panels["model_comparison"].append((f"{label} | best r{run['best']['number']} | {camera}", tile))
        diff = {pos: (219, 60, 71) if pos in original else (38, 180, 128)
                for pos in blocks if blocks[pos] != original.get(pos)}
        tile = tiles / f"{label}_diff.png"
        render_view(selected, "isometric", tile, palette, diff=diff or {(-1, -1, -1): (0, 0, 0)})
        panels["actual_edit_diff"].append((f"{label} | {len(diff)} changed/added | {len(original.keys() - blocks.keys())} removed", tile))
        summary[label] = {"iterations": metrics, "status": run["ending"], "run": str(path),
                          "changed": len(diff), "removed": len(original.keys() - blocks.keys()),
                          "model": run["best"]["identity"]["model"], "validation": load_json(path / "validation_report.json")}
        if stages := sorted(path.glob(".iteration_*/interruption.json")):
            summary[label]["incomplete_attempts"] = [
                {**load_json(stage), "path": str(stage.parent), "observations":
                 load_json(stage.parent / "observation_index.json")
                 if (stage.parent / "observation_index.json").is_file() else {}} for stage in stages]
            entries = load_json(run["lineage"][0] / "component_registry.json")
            for attempt in summary[label]["incomplete_attempts"]:
                partial = Path(attempt["path"])
                round_number = int(partial.name.split("-")[0].removeprefix(".iteration_"))
                for oid, view in attempt["observations"].items():
                    image = partial / "observations/renders" / f"{oid}.png"
                    entry = entries[view["target"]]
                    title = f"{label} | partial r{round_number} | {entry['name']} | {view['view']}"
                    panels["active_view_comparison"].append((title, image))
                    if entry["semantic_type"] in {"window", "door"}:
                        panels["window_door_grounding"].append((title + " | localization blocked", image))
        deployment.append({"scene_id": "demo-building", "method": "llm_sam" if label.endswith("SAM") else "llm",
                           "agent_version": "v5", "model": summary[label]["model"], "resolution": 64,
                           "run_id": path.name, "run_dir": str(path), "block_data": str(final / "block_data.npz"),
                           "schematic": str(final / "building.schem"), "status": "validated", "minecraft": "not_tested",
                           "block_data_sha256": sha256_file(final / "block_data.npz"), "block_count": len(blocks),
                           "initial_sha256": BASELINE_SHA, "selected": run["best"], "stopping": run["ending"]})
    for name, items in panels.items():
        if not items:
            items = [(name, text_card(tiles / f"{name}_empty.png", "No saved examples", ["See condition metrics."]))]
        montage(items, output / f"{name}.png", 4, 470, 335)
    budget = load_json(Path("outputs/budget/kirke-live-pilot-v1/budget_ledger.json"))
    charges = [row for row in budget["requests"] if row["phase"] in M16_PHASES]
    shared = load_json(REPORT / "shared/model_usage.json")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, run in summary.items():
        rows = run["iterations"]
        recharge = shared["campaign_accounted_usd"] if label.startswith("Astra") else 0
        cost = [recharge + sum(row.get("campaign_accounted_usd", 0) for row in rows[:i+1]) for i in range(len(rows))]
        axes[0].plot([r["number"] for r in rows], [r["common_proxy"] for r in rows], "o-", label=label)
        axes[1].plot(cost, [r["common_proxy"] for r in rows], "o-", label=label)
        if label.startswith("Astra"):
            phase = "m16_sam" if label.endswith("SAM") else "m16_boxes"
            total = recharge + sum(row["accounted_usd"] for row in charges if row["phase"] == phase)
            if total > cost[-1] + 1e-8:
                axes[1].scatter(total, rows[-1]["common_proxy"], marker="x", color=axes[1].lines[-1].get_color())
    for axis, xlabel in zip(axes, ("Reached iteration", "Accounted USD (× includes partial attempts)"), strict=True):
        axis.set(xlabel=xlabel, ylabel="Common Luna-reference palette proxy")
        axis.grid(alpha=.25)
    axes[0].legend()
    figure.savefig(output / "quality_cost_comparison.png", dpi=155)
    plt.close(figure)
    write_json(output / "comparison_metrics.json", summary)
    write_json(output / "run_index.json", {label: str(path) for label, path in paths.items()})
    write_json(output / "deployment_index.json", deployment)
    write_json(output / "budget_records.json", {"requests": charges, "cumulative": BudgetLedger.summary(budget)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", required=True, type=Path)
    parser.add_argument("--sam", required=True, type=Path)
    args = parser.parse_args()
    luna = load_json(Path("outputs/reports/agent-v5/run_index.json"))
    analyze({"Luna Boxes": Path(luna["V5 boxes"]), "Luna MobileSAM": Path(luna["V5 MobileSAM"]),
             "Astra Boxes": args.boxes, "Astra MobileSAM": args.sam}, REPORT)

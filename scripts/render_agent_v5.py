"""Render real V5 checkpoints, observations, SAM decisions and cost trajectories."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from scripts.render_agent_v4 import text_card
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, read_schematic


def load_run(path):
    rows = load_json(path / "iteration_metrics.json")
    last = load_json(path / "final_checkpoint.json")
    best = load_json(path / "best_checkpoint.json")
    ending = load_json(path / "stopping_report.json")
    lineage = resume_chain(Path(last["path"]), last["identity"])
    prior = None
    for state in lineage:
        folder = Path(state["path"])
        current = BlockData.load_npz(folder / "block_data.npz").to_mock_world().blocks
        if prior is not None:
            expected = {p for p in current.keys() | prior.keys() if current.get(p) != prior.get(p)}
            log = load_json(folder / "actual_edit_diff.json")
            assert expected == {tuple(x["xyz"]) for x in log}
            assert all(prior.get(tuple(row["xyz"])) == row["before"]
                       and current.get(tuple(row["xyz"])) == row["after"] for row in log)
        prior = current
    return {"path": path, "iterations": rows, "last": last, "best": best, "ending": ending,
            "lineage": {row["number"]: Path(row["path"]) for row in lineage}}


def track_cost(results, output):
    figure, panels = plt.subplots(1, 3, figsize=(12.4, 3.45), layout="constrained")
    for label, run in results.items():
        steps = [row["number"] for row in run["iterations"]]
        for ax, key, title in zip(panels, ("score", "campaign_accounted_usd", "seconds"),
                                  ("Structured palette proxy", "Cumulative accounted USD", "Cumulative wall time (s)"), strict=True):
            values = [row.get(key, 0) for row in run["iterations"]]
            if key != "score":
                values = [sum(values[:i+1]) for i in range(len(values))]
            ax.plot(steps, values, marker="o", label=label)
            ax.set_xlabel("Reached iteration")
            ax.set_title(title)
            ax.grid(alpha=.25)
        panels[0].legend()
    figure.savefig(output / "quality_cost_trajectory.png", dpi=155)
    plt.close(figure)


def overlay_prompts(rgb, path, row, parent=False):
    with Image.open(rgb) as source:
        image = source.copy()
    prompt = row.get("parent_box") if parent else (row.get("prompt") or {}).get("box")
    if prompt:
        values = [v for point in prompt for v in point] if parent else prompt
        draw = ImageDraw.Draw(image)
        draw.rectangle(values, outline="#e53d5a", width=3)
    image.save(path)


def render(boxes, sam, output):
    output.mkdir(parents=True, exist_ok=True)
    tiles = output / "tiles"
    tiles.mkdir(exist_ok=True)
    runs = {"V5 boxes": load_run(boxes), "V5 MobileSAM": load_run(sam)}
    history = load_json(Path("outputs/reports/agent-v4/focused/run_index.json"))["runs"]
    base = Path(history["Baseline"])
    palette = load_json(base / "run_config.json")["initial_identity"]["palette"]["rgb"]
    reference = Path("data/reconstruction/incoming/demo-building/reference_images/seem_reference.webp")
    index = []
    sequence, complete, local, audit, masks, diffs, functional = [], [], [], [], [], [], []
    blank = text_card(tiles / "not_reached.png", "Checkpoint not reached", ["No state was generated at this round."])
    for label, run in runs.items():
        path = run["path"]
        selected_data = BlockData.load_npz(path / "final/block_data.npz")
        if read_schematic(path / "final/building.schem").to_mock_world().blocks != selected_data.to_mock_world().blocks:
            raise ValueError("Selected schematic does not match final BlockData.")
        index.append({"scene_id": "demo-building", "method": "llm_sam" if path == sam else "llm", "agent_version": "v5",
                      "model": "gpt-6-luna", "resolution": 64, "run_id": path.name, "run_dir": str(path),
                      "block_data": str(path / "final/block_data.npz"), "schematic": str(path / "final/building.schem"),
                      "block_data_sha256": sha256_file(path / "final/block_data.npz"), "status": "validated",
                      "initial_sha256": run["best"]["identity"]["initial_sha256"],
                      "block_count": len(selected_data.coordinates), "minecraft": "not_tested",
                      "bbox": [selected_data.coordinates.min(0).tolist(), selected_data.coordinates.max(0).tolist()],
                      "selected": run["best"], "stopping": run["ending"]})
        for camera in ("isometric", "front"):
            for number in (0, 1, 3, 5, 10, None):
                folder = Path(run["best"]["path"]) if number is None else run["lineage"].get(number, path / "_unreached")
                artifact = folder / f"{camera}.png"
                use = artifact if artifact.is_file() else blank
                description = f"best iteration {run['best']['number']}" if number is None else f"iteration {number}"
                sequence.append((f"{label} | {camera} | {description}", use))
        initial_world = BlockData.load_npz(base / "block_data.npz").to_mock_world().blocks
        selected_world = selected_data.to_mock_world().blocks
        cumulative = {p: (218, 61, 81) if p in initial_world else (28, 171, 139) for p in selected_world
                      if selected_world[p] != initial_world.get(p)}
        diff_dest = tiles / f"{path.name}_cumulative_diff.png"
        render_view(selected_data, "isometric", diff_dest, palette,
                    diff=cumulative or {(-1, -1, -1): (0, 0, 0)})
        removed = len(initial_world.keys() - selected_world.keys())
        diffs.append((f"{label} | Best cumulative edit | {len(cumulative)} present, {removed} removed", diff_dest))
        considered = defaultdict(list)
        reasons = []
        semantics = load_json(Path(run["best"]["path"]) / "component_registry.json")
        for row in run["iterations"]:
            n = row["number"]
            folder = run["lineage"][n]
            task_status = load_json(folder / "task_registry.json")
            for key, task in task_status.items():
                considered[key].append(f"{n} {task['status']}")
            if not n:
                continue
            attempts = load_json(folder / "grounding_results.json")["records"]
            observations = load_json(folder / "observation_index.json")
            committed = load_json(folder / "actual_edit_diff.json")
            current = BlockData.load_npz(folder / "block_data.npz")
            if committed:
                changed = {tuple(p["xyz"]): (219, 60, 71) if p["before"] is not None else (38, 180, 128)
                           for p in committed}
                diff_path = tiles / f"{path.name}_{n}_diff.png"
                render_view(current, "isometric", diff_path, palette, diff=changed)
                diffs.append((f"{label} | iteration {n} committed {len(committed)}", diff_path))
            for oid, info in observations.items():
                row = attempts.get(oid, {})
                rgb = folder / "observations/renders" / f"{oid}.png"
                title = f"{label} | {n} | {info['target']} {info['view']}"
                local.append((title, rgb))
                reasons.append(f"{n} {info['target']} {info['view']} | {info['selection_reason']}")
                audit.append((title, folder / f"{oid}_prompt.png" if (folder / f"{oid}_prompt.png").is_file() else rgb))
                if row.get("prompt"):
                    par = tiles / f"{path.name}_{n}_{oid}_parent.png"
                    overlay_prompts(folder / info["parent_image"], par, row, parent=True)
                    audit.append((title + " | parent transform", par))
                for candidate in row.get("sam_attempts", []):
                    masks.append((title + (" | accepted" if candidate["accepted"] else f" | {candidate['reason']}"),
                                  folder / "observations" / candidate["path"]))
                if semantics[info["target"]]["semantic_type"] in {"window", "door"}:
                    functional.append((title + f" | {(row.get('opening') or {}).get('reason') or 'unresolved'}", rgb))
        for key, statuses in considered.items():
            considered[key] = " | ".join(statuses)
        cp = text_card(tiles / f"{path.name}_completion.png", label, [f"{k}: {v}" for k, v in considered.items()])
        complete.append((label, cp))
        local.append((label + " | Recorded camera reasons",
                      text_card(tiles / f"{path.name}_cameras.png", label, reasons)))
    for name, panels, cols, w, h in (
        ("refinement_trajectory", sequence, 6, 320, 250),
        ("active_view_selection", local, 4, 435, 310),
        ("localization_coordinate_audit", audit, 4, 430, 315),
        ("sam_regrounding_comparison", masks, 4, 360, 265),
        ("component_completion_trajectory", complete, 2, 740, 420),
        ("iterative_edit_diff", diffs, 3, 430, 340),
        ("functional_refinement_v5", functional, 4, 430, 315),
    ):
        if not panels:
            panels = [(name, text_card(tiles / f"{name}_empty.png", "No qualifying artifact", ["See saved run diagnostics."]))]
        montage(panels, output / f"{name}.png", cols, w, h)
    items = [("Publisher reference, pose unknown", reference)]
    for name, source in (("Baseline", Path(history["Baseline"])), ("V3", Path(history["V3 geometry"])),
                         ("V4", Path(history["V4 boxes"])), ("V5 boxes", boxes / "final"), ("V5 MobileSAM", sam / "final")):
        dest = tiles / f"{name}_selected.png"
        render_view(BlockData.load_npz(source / "block_data.npz"), "isometric", dest, palette)
        items.append((name, dest))
    montage(items, output / "agent_v5_comparison.png", 3, 520, 375)
    track_cost(runs, output)
    write_json(output / "run_index.json", {label: str(run["path"]) for label, run in runs.items()})
    write_json(output / "deployment_index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", required=True, type=Path)
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/reports/agent-v5"))
    args = parser.parse_args()
    render(args.boxes, args.sam, args.output)

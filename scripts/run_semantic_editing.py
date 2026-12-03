"""Run the Reality2Craft observation and semantic material editing pipeline."""

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import nbtlib
import numpy as np
import yaml
from openai import APIError

from src.agents.editing_tools import EditingTools, make_candidates, tool_schemas
from src.agents.openai_client import PROJECT_ROOT, OpenAIClient, load_settings
from src.agents.semantic_editing import (
    LivePlanner,
    MockPlanner,
    execute,
    live_summary,
    mock_summary,
)
from src.geometry.block_observation import BlockGeometry, GeometrySource
from src.geometry.editing_preview import (
    montage,
    render_multiview_sheet,
    render_sections,
    render_view,
)
from src.minecraft.block_data import BlockData, read_schematic, write_schematic


@dataclass
class NpzGeometry:
    directory: Path

    def blocks(self) -> BlockData:
        return BlockData.load_npz(self.directory / "block_data.npz")

    def provenance(self) -> dict:
        file = self.directory / "provenance.json"
        if file.is_file():
            metadata = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict) or not isinstance(metadata.get("source"), str):
                raise ValueError(f"Invalid geometry source metadata: {file}")
            return {**metadata, "path": str(self.directory)}
        return {"source": "OBJ-derived Minecraft blocks", "photo_registration": "unverified",
                "protection": "exterior occupancy heuristic", "path": str(self.directory)}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_photos(image_dir: Path, previews: Path) -> list[dict]:
    names = [path.name.split("_", 1)[-1] for path in sorted(previews.glob("*"))
             if path.suffix.lower() in (".jpg", ".jpeg")]
    if not names:
        available = sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
        names = [available[i] for i in np.linspace(0, len(available) - 1, min(6, len(available))).astype(int)]
    photos = []
    for name in dict.fromkeys(names[:8]):
        path = image_dir / name
        with path.open("rb") as image:
            digest = hashlib.file_digest(image, "sha256").hexdigest()
        photos.append({"id": f"I{len(photos) + 1:02d}", "path": str(path), "sha256": digest})
    if len(photos) < 6:
        raise ValueError("Select at least six distinct reference photos.")
    return photos


def make_gdpc_code(before: BlockData, after: BlockData, path: Path) -> None:
    original, result = before.to_mock_world().blocks, after.to_mock_world().blocks
    edits = [(tuple(int(p[i] - before.offset[i]) for i in range(3)), result.get(p, "minecraft:air"))
             for p in sorted(original.keys() | result.keys()) if original.get(p) != result.get(p)]
    lines = ["# Verified local block edits. Import this module to use apply(editor, origin).",
             "from gdpc import Block", "", f"EDITS = {edits!r}", "",
             "def apply(editor, origin):", "    for position, state in EDITS:",
             "        block_id, _, suffix = state.partition('[')",
             "        properties = dict(item.split('=', 1) for item in suffix[:-1].split(',')) if suffix else {}",
             "        coords = tuple(a + b for a, b in zip(origin, position, strict=True))",
             "        editor.placeBlock(coords, Block(block_id, properties))", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config: dict, output: Path, *, stage: str = "edit", live_perception: bool = False, live_editing: bool = False,
        use_cached: bool = False, root: Path = PROJECT_ROOT) -> None:
    if not 1 <= config["max_iterations"] <= 3 or config["max_tool_calls"] < 8:
        raise ValueError("Use one to three iterations and at least eight tool calls.")
    directory = root / config["source_dir"]
    geometry_source: GeometrySource = NpzGeometry(directory)
    data = geometry_source.blocks()
    provenance = geometry_source.provenance()
    schematic = directory / "building.schem"
    if data.to_mock_world().blocks != read_schematic(schematic).to_mock_world().blocks:
        raise ValueError("Input NPZ and schematic do not describe the same blocks.")
    geometry = BlockGeometry(data)
    features = config["features"]
    photos = select_photos(root / config["image_dir"], root / config["reference_selection"]) if features["original_image_input"] else []
    regions, masks = make_candidates(geometry, refine=live_editing) if features["geometry_input"] else ([], {})
    palette = config["palette"]
    output.mkdir(parents=True, exist_ok=False)
    geometry_origin = {key: provenance[key] for key in ("source", "input_kind", "backend", "photo_registration")
                       if key in provenance} if provenance.get("backend") else None
    tools = EditingTools(data, regions, masks, palette, config, output, geometry_origin=geometry_origin)
    for region in regions:
        region.current_materials = sorted(tools.get_region_materials(region.region_id)["materials"])
    write_json(output / "observation.json", {"geometry": geometry.summary(), "provenance": provenance,
                                             "photos": photos, "features": features})
    write_json(output / "tool_schemas.json", tool_schemas())
    if photos:
        montage([(f"{p['id']} | {Path(p['path']).name}", Path(p["path"])) for p in photos],
                output / "reference_images.png", 3, 320, 240)
    render_multiview_sheet(data, "before", output, tools.colors())
    render_sections(data, output / "floorplan_preview.png")
    render_sections(data, output / "vertical_sections.png", axis=0)
    np.savez_compressed(output / "region_masks.npz", **masks)
    if stage == "observation":
        write_json(output / "semantic_regions.json", [r.model_dump(mode="json") for r in regions])
        render_view(data, "isometric", output / "semantic_regions_preview.png", tools.colors(), masks=masks)
        return

    cache = root / config["cached_perception"] if use_cached and features["semantic_perception"] else None
    client = OpenAIClient(load_settings(root), output / "api_usage.jsonl") if live_perception or live_editing else None
    split_budget = live_perception and live_editing
    if live_perception and photos and features["semantic_perception"]:
        perception_budget = config["api_budget_usd"] * (0.4 if split_budget else 1.0)
        summary, mode = live_summary(client, config["model_agent"], photos, perception_budget,
                                     root / "outputs/agent_editing/cache")
    else:
        summary, mode = mock_summary(photos, cache)
    write_json(output / "semantic_summary.json", {**summary.model_dump(mode="json"), "mode": mode})
    render_view(data, "isometric", output / "semantic_regions_preview.png", tools.colors(), masks=masks)
    editing_budget = config["api_budget_usd"] * (0.6 if split_budget else 1.0)
    planner = LivePlanner(client, config["model_agent"], editing_budget) if live_editing else MockPlanner()
    planning_mode = "live" if live_editing else "mock"
    plan = planner.plan(tools, summary)
    write_json(output / "edit_plan.json", {**plan.model_dump(mode="json"), "mode": planning_mode})
    write_json(output / "semantic_regions.json", [r.model_dump(mode="json") for r in tools.regions.values()])
    validation, iterations = planner.execute(plan, tools) if live_editing else execute(plan, tools)
    edited = tools.blocks()
    shutil.copyfile(schematic, output / "before_building.schem")
    shutil.copyfile(directory / "block_data.npz", output / "before_block_data.npz")
    edited.save_npz(output / "after_block_data.npz")
    nbt = nbtlib.load(schematic, gzipped=True)
    write_schematic(edited, output / "after_building.schem", int(nbt.get("Schematic", nbt)["DataVersion"]))
    exported = read_schematic(output / "after_building.schem")
    if exported.dimensions != edited.dimensions or exported.to_mock_world().blocks != edited.to_mock_world().blocks:
        raise ValueError("Exported schematic disagrees with the edited block data.")
    make_gdpc_code(data, edited, output / "generated_edit.py")
    write_json(output / "executed_actions.json", tools.actions)
    render_multiview_sheet(edited, "after", output, tools.colors())
    if live_editing and features["visual_feedback"]:
        validation["visual"]["live_review"] = planner.review(tools, plan).model_dump(mode="json")
        tools.trace.append({"event": "live_visual_review", "verdict": validation["visual"]["live_review"]["verdict"]})
    if features["visual_feedback"]:
        visual = {}
        for view in ("front", "isometric"):
            with np.load(output / f"before_{view}.pixels.npz", allow_pickle=False) as before_map, \
                 np.load(output / f"after_{view}.pixels.npz", allow_pickle=False) as after_map:
                before_silhouette = before_map["block_index"] > 0
                after_silhouette = after_map["block_index"] > 0
                visual[view] = float((before_silhouette & after_silhouette).sum()
                                     / max(1, (before_silhouette | after_silhouette).sum()))
        validation["visual"]["before_after_silhouette_iou"] = visual
    write_json(output / "validation_report.json", validation)
    comparison = []
    for view in ("front", "isometric"):
        if photos:
            photo = photos[min(len(photos) - 1, 1 if view == "front" else 2)]
            comparison.append((f"FUNES original | {photo['id']}", Path(photo["path"])))
        comparison.extend([(f"{stage.title()} | {view}", output / f"{stage}_{view}.png") for stage in ("before", "after")])
    montage(comparison, output / "before_after_comparison.png", 3 if photos else 2, 550, 416)
    render_sections(edited, output / "interior_preview.png")
    changes = {tuple(position): [213, 87, 54] for action in tools.actions if action["status"] == "applied"
               for position, old, new in action["changes"] if old != new}
    render_view(edited, "isometric", output / "edit_diff_preview.png", tools.colors(), diff=changes)
    (output / "agent_trace.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in tools.trace), encoding="utf-8")
    usage_path = output / "api_usage.jsonl"
    api_events = [json.loads(line) for line in usage_path.read_text().splitlines()] if usage_path.exists() else []
    write_json(output / "evaluation_metrics.json", {
        "perception_mode": mode, "planning_mode": planning_mode, "iterations": iterations, "tool_calls": len(tools.trace),
        "api_requests_this_run": len(api_events), "estimated_api_cost_usd":
            sum(event["estimated_cost_usd"] or 0 for event in api_events),
        "before": {"blocks": len(data.coordinates), "materials": data.material_distribution()},
        "after": {"blocks": len(edited.coordinates), "materials": edited.material_distribution()},
        "diff": tools.get_edit_diff(), "valid": validation["valid"],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/semantic_editing.yml")
    parser.add_argument("--source-dir", type=Path, help="Override the directory containing block_data.npz and building.schem.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("observation", "edit"), default="edit")
    parser.add_argument("--max-iterations", type=int, choices=(1, 2, 3))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cached-perception", action="store_true")
    modes.add_argument("--live-perception", action="store_true", help="run authorized paid multiview perception")
    parser.add_argument("--live-editing", action="store_true", help="run authorized paid planning and function calls")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.source_dir is not None:
        config["source_dir"] = args.source_dir.resolve()
    if args.max_iterations is not None:
        config["max_iterations"] = args.max_iterations
    destination = args.output or PROJECT_ROOT / config["output_dir"]
    if args.stage == "observation" and not args.output:
        destination = destination.with_name(destination.name + "-observation")
    if destination.exists():
        parser.error("Output directory already exists. Use a different --output path.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "result"
        try:
            run(config, staged, stage=args.stage, live_perception=args.live_perception,
                live_editing=args.live_editing, use_cached=args.cached_perception)
        except (APIError, OSError, RuntimeError, ValueError) as error:
            log = staged / "api_usage.jsonl"
            if log.is_file():
                archive_path = PROJECT_ROOT / "logs/openai_usage.jsonl"
                archive_path.parent.mkdir(exist_ok=True)
                with archive_path.open("ab") as archive:
                    archive.write(log.read_bytes())
            if isinstance(error, APIError):
                parser.exit(1, f"API run failed ({type(error).__name__}). See the usage log.\n")
            raise
        staged.rename(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()

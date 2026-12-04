"""Index and compare completed M13 exports without changing historical runs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.prepare_architecture_3dgs import SCENES
from scripts.render_agent_v2 import paint_edit_coordinates, paint_section
from scripts.render_agent_v3 import material_crop
from src.experiments.artifacts import load_json, read_yaml, write_json
from src.geometry.editing_preview import VIEWS, montage, render_view
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.interior import virtual_interior_mask

BASE = Path("outputs/reports/m13-generalization")
EXPERIMENTS = Path("outputs/experiments")
MODES = ("Baseline", "Luna V3", "Luna V3 + SAM")


def placeholder(tiles, name, reason):
    path = tiles / f"{name}_unavailable.png"
    image = Image.new("RGB", (600, 455), "#edf1f6")
    draw = ImageDraw.Draw(image)
    draw.text((28, 210), reason, fill="#182a43")
    image.save(path)
    return path


def lookup(scene, label, fingerprint):
    method = "llm" if label == "Luna V3" else "llm_sam"
    group = EXPERIMENTS / scene / fingerprint / "resolution_64" / method / "gpt_a"
    runs = sorted(group.glob("m13-*/status.json"), reverse=True)
    return next((p.parent for p in runs if load_json(p)["status"] == "completed"), None)


def deployment_entry(scene, run, block, metrics):
    config = load_json(run / "run_config.json")
    return {"scene_id": scene, "method": config["method"], "agent_version": config.get("agent_version"),
            "model": config["actual_model_id"], "resolution": config["resolution"], "run_id": config["run_id"],
            "block_data": str(run / "block_data.npz"), "schematic": str(run / "building.schem"),
            "bbox": [block.coordinates.min(0).tolist(), block.coordinates.max(0).tolist()],
            "dimensions": block.dimensions, "block_count": len(block.coordinates),
            "initial_sha256": metrics["initial_block_data_sha256"],
            "status": "validated", "minecraft": "not_tested"}


def render_spandet_models(output):
    scene = "spandet-kirke"
    baseline = load_json(BASE / scene / "baseline_64.json")
    fingerprint = baseline["input_fingerprint"]
    root = EXPERIMENTS / scene / fingerprint / "resolution_64" / "llm"
    lunadir = lookup(scene, "Luna V3", fingerprint)
    if lunadir is None:
        return {}
    runs = {"Luna": lunadir}
    for model, alias in (("Terra", "gpt_b"), ("Sol", "gpt_c")):
        prefix = alias.replace("_", "-")
        statuses = sorted((root / alias).glob(f"m13-spandet-{prefix}-*/status.json"), reverse=True)
        run = next((p.parent for p in statuses if load_json(p)["status"] == "completed"), None)
        if run is None:
            return {}
        runs[model] = run
    initial = BlockData.load_npz(Path(baseline["run_dir"]) / "block_data.npz").to_mock_world().blocks
    colors = load_json(lunadir / "run_config.json")["initial_identity"]["palette"]["rgb"]
    columns = [("Publisher reference", Path("data/reconstruction/incoming") / scene / "reference_images/publisher.webp")]
    results = {}
    for model, run in runs.items():
        block = BlockData.load_npz(run / "block_data.npz")
        final = block.to_mock_world().blocks
        assert read_schematic(run / "building.schem").to_mock_world().blocks == final
        assert initial.keys() == final.keys()
        metrics = load_json(run / "metrics.json")
        changes = sum(final[pos] != initial[pos] for pos in final)
        assert changes == metrics["material_changes"]
        preview = output / "tiles" / f"spandet_{model.lower()}_matched.png"
        render_view(block, "isometric", preview, colors)
        columns.append((f"{model} | {changes:,} changes", preview))
        results[model] = {"run_dir": str(run), "deployment": deployment_entry(scene, run, block, metrics),
                          "metrics": metrics}
    montage(columns, output / "spandet_model_comparison.png", 4, 405, 300)
    write_json(output / "spandet_model_comparison.json", results)
    return results


def build(output):
    tiles = output / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    historical = load_json(Path("outputs/reports/agent-v3/run_index.json"))
    past = {mode: Path(historical[key]) for mode, key in zip(
        MODES, ("Baseline", "Luna V3", "Luna V3 + SAM"), strict=True)}
    registry = read_yaml(Path("data/scenes/registry.yml"))["scenes"]
    rows, data_tiles, deployment, scene_summaries = [], [], [], {}
    for scene in ("demo-building", *SCENES):
        name = registry[scene]["display_name"]
        folder = BASE / scene
        baseline = folder / "baseline_64.json"
        gate_file = folder / "quality_gate.json"
        reasons = load_json(gate_file) if gate_file.is_file() else {"status": "unavailable"}
        if scene == "demo-building":
            runs = past.copy()
            source = Path("data/reconstruction/incoming/demo-building/seem_reference.webp")
            if not source.is_file():
                source = Path(load_json(past["Luna V3"] / "run_config.json")["reference_images"][0]["path"])
            source_image = source
            source128 = Path("outputs/gaussian_conversion/demo-building/resolution_128/preview_isometric.png")
            sample = Path("outputs/gaussian_conversion/demo-building/resolution_64/gaussian_crop_preview.png")
        elif baseline.is_file():
            cfg = load_json(baseline)
            runs = {MODES[0]: Path(cfg["run_dir"]), **{label: lookup(scene, label, cfg["input_fingerprint"])
                                                      for label in MODES[1:]}}
            source_image = Path("data/reconstruction/incoming") / scene / "reference_images/publisher.webp"
            source128 = folder / "comparison_tiles/128_isometric.png"
            sample = Path(cfg["cache_dir"]) / "gaussian_crop_preview.png"
        else:
            runs = dict.fromkeys(MODES)
            source_image = source128 = sample = placeholder(tiles, scene, reasons["status"])
        images = {}
        crops, diffs = [], []
        summaries = {}
        root_baseline = runs[MODES[0]]
        initial = BlockData.load_npz(root_baseline / "block_data.npz") if root_baseline else None
        baseline_hash = load_json(root_baseline / "metrics.json")["initial_block_data_sha256"] if initial else None
        colors = load_json(root_baseline / "run_config.json")["initial_identity"]["palette"]["rgb"] if initial else {}
        for mode, run in runs.items():
            if not run:
                for view in VIEWS:
                    images[mode, view] = placeholder(tiles, f"{scene}_{mode}_{view}", "Condition unavailable")
                summaries[mode] = {"status": "unavailable"}
                continue
            m = load_json(run / "metrics.json")
            block = BlockData.load_npz(run / "block_data.npz")
            current = block.to_mock_world().blocks
            assert read_schematic(run / "building.schem").to_mock_world().blocks == current
            assert baseline_hash == m["initial_block_data_sha256"]
            for view in VIEWS:
                png = tiles / f"{scene}_{mode}_{view}.png"
                render_view(block, view, png, colors)
                images[mode, view] = png
            item = deployment_entry(scene, run, block, m)
            deployment.append(item)
            summaries[mode] = {"deployment": item, "metrics": m}
            if mode == MODES[0]:
                continue
            base_blocks = initial.to_mock_world().blocks
            assert base_blocks.keys() == current.keys()
            changed = {p: [219, 77, 47] for p in current if current[p] != base_blocks[p]}
            assert len(changed) == m["material_changes"]
            coord = tiles / f"{scene}_{mode}_diff.png"
            paint_edit_coordinates(changed, {}, coord)
            iso = tiles / f"{scene}_{mode}_iso_diff.png"
            render_view(block, "isometric", iso, colors, diff=changed or {(-1, -1, -1): []})
            diffs.extend(((f"{mode} | {len(changed)} committed changes", iso), (f"{mode} | changed coordinates", coord)))
            comp = run / "component_completion.json"
            if comp.is_file():
                summaries[mode]["completion"] = load_json(comp)
            before = images[MODES[0], "isometric"]
            crops.extend((("Publisher reference", source_image), ("Baseline | matched view", before),
                          (f"{mode} | after", images[mode, "isometric"])))
            if (run / "component_assembly.png").is_file():
                crops.append((f"{mode} | assembly; colors are labels", run / "component_assembly.png"))
            if (run / "component_conflicts.png").is_file():
                crops.append((f"{mode} | protected and unresolved", run / "component_conflicts.png"))
            transactions = run / "component_edit_transactions.json"
            if transactions.is_file():
                for action in load_json(transactions):
                    if action["state"] != "applied" or not action.get("change_mask"):
                        continue
                    positions = set(map(tuple, action["change_mask"]))
                    for label, blocks in (("before", base_blocks), ("after", current)):
                        crop = tiles / f"{scene}_{len(crops)}_{label}_local.png"
                        material_crop(initial, blocks, positions, colors, crop)
                        crops.append((f"{mode} | {action['region_scope']} {label}", crop))
        for label, image in (("Publisher reference", source_image), ("Gaussian centers", sample),
                            ("Baseline 64", images[MODES[0], "isometric"]), ("Baseline 128", source128)):
            if image.is_file():
                data_tiles.append((f"{name} | {label}", image))
            else:
                data_tiles.append((f"{name} | {label}", placeholder(tiles, f"{scene}_{label}", "Unavailable")))
        rows.extend([(f"{name} | reference", source_image),
                     *[(f"{name} | {mode}", images[mode, "isometric"]) for mode in MODES]])
        montage([(f"{mode} | {view}", images[mode, view]) for view in VIEWS for mode in MODES],
                output / f"{scene}_method_comparison.png", 3, 400, 300)
        if crops:
            montage(crops, output / f"{scene}_component_material_comparison.png", 3, 460, 330)
        if diffs:
            montage(diffs, output / f"{scene}_actual_edit_diff.png", 2, 475, 345)
        if initial is not None and (folder / "openings_128.png").is_file():
            montage([("Publisher render", source_image), ("Baseline 64 | front", images[MODES[0], "front"]),
                     ("128 | opening hypotheses, function unverified", folder / "openings_128.png")],
                    output / f"{scene}_functional_comparison.png", 3, 460, 340)
            envelope = virtual_interior_mask(initial)
            panel = []
            for label, mask in (("Virtual envelope", envelope.envelope), ("Uncertain boundary", envelope.uncertain),
                                ("Verified core", envelope.core), ("Protected exterior", envelope.protected),
                                ("Eligible removal", envelope.removal), ("Supported floor", envelope.floor_candidates)):
                path = tiles / f"{scene}_interior_{len(panel)}.png"
                paint_section(mask, label, path)
                panel.append((label, path))
            montage(panel, output / f"{scene}_interior_comparison.png", 3, 400, 310)
        sam_run = runs[MODES[-1]]
        ground = Path("outputs/grounding") / scene / "m13-auto-64"
        if scene == "demo-building":
            historical_config = load_json(past[MODES[-1]] / "run_config.json")["experiment_config"]
            ground = Path(historical_config["sam_manifest"]).parent
        if (ground / "grounding_manifest.json").is_file():
            lifted = {}
            for row in load_json(ground / "grounding_manifest.json")["regions"]:
                with np.load(ground / row["coordinates"], allow_pickle=False) as archive:
                    lifted[row["region_id"]] = archive["coordinates"]
            panels = []
            for row in load_json(ground / "segmentation.json")["masks"][:3]:
                panels.extend(((f"{row['view']} | Automatic prompt", ground / "prompts" / f"{row['view']}_{row['label']}.png"),
                               (f"{row['view']} | Actual MobileSAM mask", ground / row["overlay"])))
            lifted_path = tiles / f"{scene}_lifted.png"
            render_view(initial, "isometric", lifted_path, colors, masks=dict(list(lifted.items())[:8]))
            panels.append(("Lifted visible voxel regions", lifted_path))
            sa = folder / "sam_assembly.png"
            if sam_run and not sa.is_file():
                sa = sam_run / "component_assembly.png"
            if sa.is_file():
                panels.append(("Geometry and SAM component assembly", sa))
            if sam_run and (sam_run / "component_region_provenance.json").is_file():
                origin = load_json(sam_run / "component_region_provenance.json")
                edit = {tuple(d["xyz"]): [35, 163, 136] if d["basis"] != "geometry_only" else [225, 78, 50] for d in origin}
                contrast = tiles / f"{scene}_sam_edits.png"
                final_data = BlockData.load_npz(sam_run / "block_data.npz")
                render_view(final_data, "isometric", contrast, colors, diff=edit or {(-1, -1, -1): []})
                panels.append(("Actual edits | teal SAM agreement, red geometry only", contrast))
            montage(panels, output / f"{scene}_sam_grounding.png", 2, 450, 330)
        summary = {"quality_gate": reasons, "conditions": summaries}
        baseline128 = folder / "baseline_128.json"
        if baseline128.is_file():
            run = Path(load_json(baseline128)["run_dir"])
            block = BlockData.load_npz(run / "block_data.npz")
            assert read_schematic(run / "building.schem").to_mock_world().blocks == block.to_mock_world().blocks
            metrics = load_json(run / "metrics.json")
            item = deployment_entry(scene, run, block, metrics)
            deployment.append(item)
            summary["baseline_128"] = {"deployment": item, "metrics": metrics}
        scene_summaries[scene] = summary
    montage(rows, output / "generalization_comparison.png", 4, 405, 300)
    montage(data_tiles, output / "dataset_overview.png", 4, 405, 300)
    if (BASE / "spandet-kirke" / "baseline_64.json").is_file():
        models = render_spandet_models(output)
        supplementary = {name: row for name, row in models.items() if name != "Luna"}
        if supplementary:
            scene_summaries["spandet-kirke"]["supplementary_models"] = supplementary
            deployment.extend(row["deployment"] for row in supplementary.values())
    write_json(output / "deployment_index.json", deployment)
    write_json(output / "run_index.json", scene_summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE)
    args = parser.parse_args()
    build(args.output)

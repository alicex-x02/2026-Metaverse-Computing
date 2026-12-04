"""Run architectural CPU baselines and offline V3 geometry/MobileSAM preparation."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.generate_sam_prompts import generate
from scripts.lift_automatic_sam import REVISION, lift
from scripts.prepare_sam_views import prepare
from src.agents.global_agent import GlobalAgent
from src.agents.grounding.base import GroundingInput
from src.agents.grounding.sam_adapter import SamAdapter
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.experiments.runner import execute_plan, plan_run
from src.experiments.schemas import MethodConfig, MethodContext
from src.geometry.editing_preview import VIEWS, montage, render_view
from src.minecraft.block_data import BlockData


def baseline(scene, resolution, experiments, report):
    key = report / f"baseline_{resolution}.json"
    plan = plan_run(scene, "baseline", resolution, "cpu", config_path=Path("configs/experiments/architecture_baseline.yml"))
    if key.is_file():
        record = load_json(key)
        if record["input_fingerprint"] != plan.fingerprint:
            raise ValueError("The stored M13 baseline predates the scene ROI or input. Use a new report directory.")
        return Path(record["run_dir"]), Path(record["cache_dir"])
    result, = execute_plan(plan, experiments, run_name="m13-baseline")
    if result["status"] != "completed":
        raise ValueError(str(result))
    run = Path(result["run_dir"])
    bundle = load_json(run / "input_manifest.json")
    cache = Path(bundle["cache_dir"])
    (run / "voxel_data.npz").hardlink_to(cache / "voxel_data.npz")
    write_json(key, {**result, "cache_dir": str(cache), "input_fingerprint": plan.fingerprint,
                     "initial_sha256": bundle["initial_block_data_sha256"]})
    return run, cache


def geometry(scene, cache, report, regions=(), *, resolution=64):
    plan = plan_run(scene, "baseline", resolution, "cpu", config_path=Path("configs/experiments/architecture_baseline.yml"))
    initial = BlockData.load_npz(cache / "block_data.npz")
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        work = scratch / "input"
        work.mkdir()
        cfg = MethodConfig(method="llm", mode="observation", agent_version="v3",
                           semantic_agent=Path("configs/agents/v3/semantic_agent.yml"))
        context = MethodContext(plan.root, plan.scene, initial, work, plan.scene.input_ply,
                                load_json(cache / "coordinate_transform.json"), plan.references, plan.cameras,
                                cfg, None, None, None, scratch, plan.initial.colors, grounded_regions=tuple(regions))
        agent = GlobalAgent(context)
        assembly = agent.assembly
        result = {"initial_sha256": sha256_file(cache / "block_data.npz"),
                  "geometry": assembly.summaries(), "sam_registry": assembly.sam_registry,
                  "opening_hypotheses": {name: {"type": patch.kind, "voxel_count": len(patch.cells)}
                                         for name, patch in agent.editor.regions.items()
                                         if patch.kind in {"window", "door"}},
                  "interior_envelope": agent.editor.inside.report(), "assembly_conflicts": len(assembly.conflicting),
                  "camera_registration_status": "publisher reference unregistered"}
        prefix = "sam" if regions else "geometry_128" if resolution == 128 else "geometry"
        agent.output = report
        agent._overlay(initial, {name: group.accepted for name, group in assembly.groups.items()}, f"{prefix}_assembly")
        if resolution == 128:
            agent._overlay(initial, {key: p.cells for key, p in agent.editor.regions.items()
                                     if p.kind in {"window", "door"}}, "openings_128", "front")
        write_json(report / f"{prefix}_offline.json", result)
        return result, context


def grounding(scene, context, cache, ground, args):
    if not (ground / "views.json").is_file():
        prepare(cache, ground)
    if not (ground / "automatic_prompts.yml").is_file():
        generate(ground, cache)
    if not (ground / "segmentation.json").is_file():
        env = {**os.environ, "PYTHONPATH": str(args.sam_source)}
        subprocess.run([str(args.sam_python), "-m", "scripts.run_sam_segmentation", "--views", str(ground),
                        "--prompts", str(ground / "automatic_prompts.yml"),
                        "--checkpoint", str(args.sam_source / "weights/mobile_sam.pt"),
                        "--revision", REVISION, "--automatic"], env=env, check=True)
    manifest = ground / "grounding_manifest.json"
    if not manifest.is_file():
        lift(ground)
    return SamAdapter(manifest, require_automatic=True).ground(GroundingInput(
        context.reference_images, context.input_ply, None, context.coordinate_transform, ("wall", "roof"),
        context.initial, sha256_file(cache / "block_data.npz"),
    ))


def compare(report, run64, cache64, run128, cache128, source):
    if (report / "baseline_comparison.png").is_file():
        return
    images = report / "comparison_tiles"
    images.mkdir(exist_ok=True)
    columns = []
    data = [BlockData.load_npz(run / "block_data.npz") for run in (run64, run128)]
    rgb = load_json(cache64 / "conversion_report.json")["palette"]["rgb"]
    for view in VIEWS:
        for resolution, block in zip((64, 128), data, strict=True):
            target = images / f"{resolution}_{view}.png"
            render_view(block, view, target, rgb)
            columns.append((f"CPU {resolution} | {view}", target))
    montage(columns, report / "baseline_comparison.png", 2, 560, 400)
    montage([("Publisher preview | camera unregistered", source / "reference_images/publisher.webp"),
             ("Conversion source | sampled Gaussian centers", cache128 / "gaussian_crop_preview.png"),
             ("CPU Baseline 64 | isometric", images / "64_isometric.png"),
             ("CPU Baseline 128 | isometric", images / "128_isometric.png")],
            report / "reference_comparison.png", 2, 640, 435)


def record_preprocessing(scene, source):
    settings = read_yaml(Path("configs/gaussian_architecture_m13.yml"))["scenes"][scene]
    write_json(source / "coordinate_system.json", {"up_axis": settings["up_axis"], "units": "relative scene units",
              "evidence": "published roof orientation checked against the raw XYZ Gaussian projections",
              "camera_registration": "unavailable"})
    pre = source / "preprocessing_report.json"
    write_json(pre, {**load_json(pre), "conversion_roi_raw_xyz": settings["roi"], "min_alpha": .05,
                     "roi_method": "manual bounding box around the main building drawn from raw sampled projections",
                     "geometry_edit_before_conversion": False})


def run(scene, args):
    report = args.report / scene
    report.mkdir(parents=True, exist_ok=True)
    source = Path("data/reconstruction/incoming") / scene
    record_preprocessing(scene, source)
    run64, cache64 = baseline(scene, 64, args.experiments, report)
    run128, cache128 = baseline(scene, 128, args.experiments, report)
    compare(report, run64, cache64, run128, cache128, source)
    _, context = geometry(scene, cache64, report)
    geometry(scene, cache128, report, resolution=128)
    ground = args.grounding / scene / "m13-auto-64"
    try:
        regions = grounding(scene, context, cache64, ground, args)
        geometry(scene, cache64, report, regions)
        status = {"status": "registered", "regions": len(regions), "manifest": str(ground / "grounding_manifest.json"),
                  "initial_sha256": sha256_file(cache64 / "block_data.npz")}
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        status = {"status": "unresolved", "reason": str(error)}
    write_json(report / "grounding_status.json", status)
    print(scene, status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--experiments", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/m13-generalization"))
    parser.add_argument("--grounding", type=Path, default=Path("outputs/grounding"))
    parser.add_argument("--sam-python", type=Path, required=True)
    parser.add_argument("--sam-source", type=Path, required=True)
    options = parser.parse_args()
    for scene_id in options.scenes:
        run(scene_id, options)

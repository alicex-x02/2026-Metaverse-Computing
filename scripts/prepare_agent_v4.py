"""Preflight historical inputs, actual CPU segmentation and 128 geometry without API requests."""

import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np

from scripts.prepare_sam_views import prepare
from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.grounding.semantic_v4 import (
    MobileSAM,
    RegisteredView,
    filter_mask,
    read_binary,
)
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.minecraft.block_data import BlockData
from src.minecraft.interior import virtual_interior_mask


def run(output):
    hist = load_json(Path("outputs/reports/agent-v3/prior_artifact_hashes.json"))
    for name, expected in hist.items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Historical artifact mismatch: {name}")
    output.mkdir(parents=True, exist_ok=False)
    source = Path("outputs/gaussian_conversion/demo-building")
    revision = read_yaml(Path("configs/agents/v4/semantic_agent.yml"))["sam_revision"]
    cached = Path("outputs/grounding/demo-building/agent-v2-auto-v1/automatic_prompts.yml")
    fixture = next(iter(read_yaml(cached)["front"].values()))
    sam_dir = output / "cpu_smoke"
    prepare(source / "resolution_64", sam_dir)
    baseline_hash = load_json(sam_dir / "views.json")["initial_block_data_sha256"]
    if baseline_hash != "88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373":
        raise ValueError("Archived initial hash changed.")
    sampler = MobileSAM(revision)
    inference = sampler.segment(sam_dir, {"front": {"offline_fixture": fixture}}, prompt_source="archived_geometry_smoke")
    view = RegisteredView.load(sam_dir, "front")
    raw = read_binary(sam_dir / inference["masks"][0]["mask"])
    if not raw.any() or not view.lift(raw):
        raise ValueError("CPU smoke did not produce a liftable mask.")
    audit = {}
    for size in (64, 128):
        origin = source / f"resolution_{size}"
        data = BlockData.load_npz(origin / "block_data.npz")
        palette = load_json(origin / "conversion_report.json")["palette"]["rgb"]
        inside = virtual_interior_mask(data)
        proposals = surface_candidates(data, palette, inside)
        audit[size] = {"initial_hash": sha256_file(origin / "block_data.npz"), "blocks": len(data.coordinates),
                       "window_groups": sum(p.kind == "window" for p in proposals.values()),
                       "door_groups": sum(p.kind == "door" for p in proposals.values()), "interior": inside.report()}
    prepare(source / "resolution_128", output / "registered_128")
    _mask, verdict = filter_mask(raw, view, fixture)
    write_json(output / "offline_verification.json", {"artifact_hashes": len(hist), "baseline_hash": baseline_hash,
               "cpu_smoke": {"source": "archived geometry fixture (no live semantic claim)",
                             "visible_voxels": len(view.lift(raw)), "raw_pixels": int(np.count_nonzero(raw)),
                             "duration": inference["runtime_seconds"], "prompt_gate": verdict}, "resolutions": audit})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/reports/agent-v4") / f"offline-{uuid4().hex[:10]}")
    run(parser.parse_args().output)

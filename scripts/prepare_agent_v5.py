"""Audit archived V4 pixel frames and exercise V5 registered masks without API calls."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.grounding.iterative_v5 import sam_candidates
from src.agents.grounding.semantic_v4 import (
    MobileSAM,
    RegisteredView,
    opening_hypothesis,
)
from src.agents.observation.registered_v5 import Observer
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.minecraft.block_data import BlockData
from src.minecraft.interior import virtual_interior_mask

BASE = Path("outputs/gaussian_conversion/demo-building")
REPORT = Path("outputs/reports/agent-v5")


def audit(folder):
    historical = load_json(Path("outputs/reports/agent-v3/prior_artifact_hashes.json"))
    assert all(sha256_file(Path(path)) == digest for path, digest in historical.items())
    for resolution, expected in {
        64: "88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373",
        128: "9c718dcd5ca1a164f2308f13d586bea2a0b8db17c3a5bc3adb40e0b2f4da5212",
    }.items():
        assert sha256_file(BASE / f"resolution_{resolution}/block_data.npz") == expected
    index = load_json(Path("outputs/reports/agent-v4/focused/run_index.json"))
    run = Path(index["runs"]["V4 + MobileSAM"])
    root = Path(load_json(run / "shared_evidence.json")["folder"]) / "registered"
    segmentation = load_json(root / "segmentation.json")["masks"]
    prompts = load_json(run / "sam_prompt_manifest.json")
    palette = load_json(BASE / "resolution_64/conversion_report.json")["palette"]["rgb"]
    data = BlockData.load_npz(BASE / "resolution_64/block_data.npz")
    rows = []
    for row in segmentation:
        view = RegisteredView.load(root, row["view"])
        assert sha256_file(root / "renders" / f"{row['view']}.png") == row["image_sha256"]
        assert sha256_file(root / "renders" / f"{row['view']}.pixels.npz") == row["visibility_sha256"]
        assert sha256_file(root / "cameras" / f"{row['view']}.projection.json") == row["camera_sha256"]
        loc = prompts[row["label"]]["localization"]
        size = view.pixels.shape[::-1]
        raw = np.asarray(loc["box"]).reshape(2, 2)
        predicted = (raw * (np.asarray(size) - 1)).round().astype(int).ravel()
        assert predicted.tolist() == row["prompt"]["box"]
        x, y, _ = row["prompt"]["points"][0]
        rows.append({"prompt": row["label"], "instance_id": loc["instance_id"], "view": row["view"],
                     "frame_size": list(size), "positive_hit": None, "sam_box_verified": True})
        if code := view.pixels[y, x]:
            rows[-1]["positive_hit"] = list(map(int, np.unravel_index(code - 1, view.dimensions)))
    obs = Observer(folder, data, palette, sha256_file(BASE / "resolution_64/block_data.npz"))
    _, clean, mapping, record = obs.observe("front", "smoke", set(), False)
    old = next(row for row in segmentation if row["view"] == "front" and row["label"] == "p002")
    x0, y0, _, _ = mapping.bounds
    x1, y1, x2, y2 = old["prompt"]["box"]
    prompt = {"box": [x1-x0, y1-y0, x2-x0, y2-y0],
              "points": [[x-x0, y-y0, sign] for x, y, sign in old["prompt"]["points"]]}
    write_json(obs.observations / "views.json", obs.manifest)
    revision = read_yaml(Path("configs/agents/v5/semantic_agent.yml"))["sam_revision"]
    inference = MobileSAM(revision).segment(obs.observations, {"smoke": {"smoke": prompt}},
                                             prompt_source="archived_v4_coordinate_fixture")
    raw = inference["masks"][0]
    assert raw["image_sha256"] == record["image_sha256"] and raw["visibility_sha256"] == record["visibility_sha256"]
    mask, attempts = sam_candidates(obs.observations, {**raw, "opening": False}, clean, prompt)
    assert inference["runtime_seconds"] > 0
    overlay = Image.open(obs.observations / "renders/smoke.png").convert("RGB")
    drawn = ImageDraw.Draw(overlay)
    drawn.rectangle(prompt["box"], outline="red", width=3)
    for x,y,sign in prompt["points"]:
        drawn.ellipse((x-3,y-3,x+3,y+3), fill="green" if sign else "red")
    overlay.save(folder / "offline_prompt.png")
    high = BlockData.load_npz(BASE / "resolution_128/block_data.npz")
    patches = surface_candidates(high, palette, virtual_interior_mask(high))
    higher = folder / "offline_128"
    higher.mkdir()
    obs128 = Observer(higher, high, palette, sha256_file(BASE / "resolution_128/block_data.npz"))
    openings = []
    for key, patch in patches.items():
        if patch.kind not in {"door", "window"}:
            continue
        evidence = obs128.inventory(("front", "back", "left", "right"), patch.cells)
        camera = max(evidence, key=lambda name: evidence[name]["visible_target_proxy"] or 0)
        _, view, _, camera_record = obs128.observe(camera, key.lower(), patch.cells, True)
        codes = np.ravel_multi_index(np.asarray(sorted(patch.cells)).T, view.dimensions) + 1
        match = np.isin(view.pixels, codes)
        ys, xs = np.where(match)
        if not len(xs):
            continue
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        roi = np.zeros_like(match)
        roi[box[1]:box[3]+1, box[0]:box[2]+1] = True
        result = opening_hypothesis(view, roi, {"box": box}, obs128.occupied, patch.kind)
        openings.append({"id": key, "camera": camera_record, "type": patch.kind,
                         "verified": result.get("verified", False), "reason": result["reason"],
                         "air_cells": len(result["cells"])})
    write_json(folder / "coordinate_audit.json", {"historical_hashes_passed": len(historical), "v4_verified": rows,
               "v4_input": "full registered 860x650 canvas includes margins; transmitted and segmentation frames match",
               "offline_sam": {"attempts": attempts, "actual_seconds": inference["runtime_seconds"],
                               "visible_voxels": len(clean.lift(mask)) if mask is not None else 0},
               "128_geometry_only": openings})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "offline")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    audit(args.output)

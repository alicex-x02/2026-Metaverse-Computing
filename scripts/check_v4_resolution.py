"""Check registered 64-to-128 localization hypotheses without model requests."""

import argparse
from pathlib import Path

import numpy as np

from src.agents.grounding.semantic_v4 import RegisteredView, bmask, opening_hypothesis
from src.experiments.artifacts import load_json, write_json
from src.minecraft.block_data import BlockData


def inspect(run, offline):
    shared = Path(load_json(run / "shared_evidence.json")["folder"]) / "registered"
    archive = Path("outputs/gaussian_conversion/demo-building/resolution_128/block_data.npz")
    data = BlockData.load_npz(archive)
    occupied = set(map(tuple, data.coordinates.tolist()))
    entries = load_json(run / "component_registry.json")
    results = []
    for label, row in load_json(run / "sam_prompt_manifest.json").items():
        loc = row["localization"]
        entry = entries[loc["instance_id"]]
        kind = entry["semantic_type"]
        if kind not in {"window", "door"}:
            continue
        old, new = (RegisteredView.load(folder, loc["view"]) for folder in (shared, offline / "registered_128"))
        if np.count_nonzero(old.camera["camera_direction"]) != 1 or old.camera["camera_direction"][1]:
            continue
        box = np.asarray(row["prompt"]["box"]).reshape(2, 2)
        source_center = old.project((np.asarray(old.dimensions) - 1) / 2)
        target_center = new.project((np.asarray(new.dimensions) - 1) / 2)
        relative_scale = max(new.dimensions) / max(old.dimensions) * new.camera["scale"] / old.camera["scale"]
        projected = (box - source_center) * relative_scale + target_center
        adjusted = np.clip(np.rint(projected).astype(int), 0, np.asarray(new.pixels.shape[::-1]) - 1).reshape(-1)
        finding = opening_hypothesis(new, bmask(new.pixels.shape, adjusted), {"box": adjusted}, occupied, kind)
        results.append({"prompt": label, "semantic_type": kind, "view": loc["view"], "box": adjusted.tolist(),
                        **{field: sorted(value) if isinstance(value, set) else value for field, value in finding.items()}})
    write_json(offline.parent / "resolution_128_opening_audit.json", {
        "basis": "64 semantic registered viewing hypotheses scaled between orthographic voxel previews",
        "interpretation": "sensitivity audit without new perception, cannot establish pixel correspondence with publisher",
        "hypotheses": results, "verified": sum(row.get("verified", False) for row in results),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--offline", type=Path, default=Path("outputs/reports/agent-v4/offline-preflight"))
    args = parser.parse_args()
    inspect(args.run, args.offline)

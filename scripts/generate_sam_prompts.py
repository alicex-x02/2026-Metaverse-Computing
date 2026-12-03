"""Generate deterministic MobileSAM prompts from visible geometry candidates."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

from src.agents.grounding.candidate_regions import surface_candidates
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.minecraft.block_data import BlockData
from src.minecraft.interior import virtual_interior_mask

VERSION = "visible-candidate-box-points-v1"


def prompt(ids, target, competing):
    chosen = np.isin(ids, target)
    yy, xx = np.where(chosen)
    if len(xx) < 100 or np.ptp(xx) < 12 or np.ptp(yy) < 12:
        return None
    a, b, c, d = int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())
    if len(xx) / ((c-a+1)*(d-b+1)) < .17:
        return None
    distance = ndimage.distance_transform_edt(chosen)
    points = []
    for _ in range(3):
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        if distance[y, x] < 2:
            break
        points.append([int(x), int(y), 1])
        distance[max(0, y-22):y+23, max(0, x-22):x+23] = 0
    nearby = ndimage.binary_dilation(chosen, iterations=9) & ~chosen
    negatives = np.argwhere(nearby & np.isin(ids, competing))
    for y, x in negatives[np.linspace(0, len(negatives)-1, min(2, len(negatives)), dtype=int)]:
        points.append([int(x), int(y), 0])
    return {"box": [a, b, c, d], "points": points} if points else None


def generate(root: Path, source: Path):
    body = load_json(root / "views.json")
    initial = source / "block_data.npz"
    if body["initial_block_data_sha256"] != sha256_file(initial):
        raise ValueError("Prompt source and registered projections have different initial identities.")
    data = BlockData.load_npz(initial)
    colors = load_json(source / "conversion_report.json")["palette"]["rgb"]
    regions = surface_candidates(data, colors, virtual_interior_mask(data))
    regions = {k: p for k, p in regions.items() if p.kind in {"wall", "roof"} and len(p.cells) >= 22}
    ids_by_region = {k: 1+np.ravel_multi_index(np.asarray(sorted(p.cells)).T, data.dimensions)
                     for k, p in regions.items()}
    generated = {}
    records = {}
    (root / "prompts").mkdir(exist_ok=False)
    for view, files in body["views"].items():
        with np.load(root / files["visible_voxels"], allow_pickle=False) as handle:
            ids = handle["block_index"]
        for key, patch in regions.items():
            if view not in patch.geometry_metadata["views"]:
                continue
            competitors = np.concatenate([np.array([0]), *[ids_by_region[k] for k, p in regions.items() if p.kind != patch.kind]])
            entry = prompt(ids, ids_by_region[key], competitors)
            if not entry:
                continue
            generated.setdefault(view, {})[key] = entry
            records[f"{view}:{key}"] = {**entry, "view_id": view, "geometry_candidate_id": key,
                                       "semantic_type_hypothesis": patch.label, "component_id": None,
                                       "automatic": True, "manual_intervention": False}
            with Image.open(root / files["image"]) as im:
                im = im.convert("RGB")
                draw = ImageDraw.Draw(im)
                draw.rectangle(entry["box"], outline="#ef913d", width=3)
                for x, y, sign in entry["points"]:
                    draw.ellipse((x-5, y-5, x+5, y+5), fill="#30a567" if sign else "#e14054")
                im.save(root / "prompts" / f"{view}_{key}.png")
    if not records:
        raise ValueError("No valid automatically visible prompts.")
    write_json(root / "prompt_provenance.json", {"version": VERSION, "initial_block_data_sha256": sha256_file(initial),
               "views_sha256": sha256_file(root / "views.json"), "records": records,
               "candidates": {k: {"label": p.label, "compatible_types": p.geometry_metadata["compatible_types"],
                                  "voxel_count": len(p.cells)} for k, p in regions.items()}})
    np.savez_compressed(root / "prompt_candidates.npz", **ids_by_region)
    (root / "automatic_prompts.yml").write_text(yaml.safe_dump(generated, sort_keys=False), encoding="utf-8")
    print(f"{len(records)} automatic prompts across {len(generated)} views")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    generate(args.views, args.source)


if __name__ == "__main__":
    main()

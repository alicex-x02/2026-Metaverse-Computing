"""Fuse automatic MobileSAM masks in the registered visible voxel frame."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.generate_sam_prompts import VERSION
from scripts.lift_sam_masks import vote
from src.experiments.artifacts import load_json, sha256_file, write_json

REVISION = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"
WEIGHTS = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"


def fuse_votes(views):
    visible = np.sum([row[1] for row in views], axis=0)
    positive = np.sum([row[2] for row in views], axis=0)
    return visible, positive, (positive > 0) & (positive >= .60 * visible)


def conflicting_types(masks, size):
    return np.sum(list(masks.values()), axis=0) > 1 if masks else np.zeros(size, dtype=bool)


def lift(root):
    view_file = root / "views.json"
    views = load_json(view_file)
    provenance_file = root / "prompt_provenance.json"
    provenance = load_json(provenance_file)
    segmentation = root / "segmentation.json"
    inference = load_json(segmentation)
    if (provenance["version"] != VERSION or inference["revision"] != REVISION
            or inference["checkpoint_sha256"] != WEIGHTS or inference["prompt_source"] != "automatic_geometry"
            or provenance["views_sha256"] != sha256_file(view_file)
            or provenance["initial_block_data_sha256"] != views["initial_block_data_sha256"]
            or inference["prompt_file_sha256"] != sha256_file(root / "automatic_prompts.yml")):
        raise ValueError("Automatic SAM provenance does not match the pinned renderer inputs and inference.")
    with np.load(root / "prompt_candidates.npz", allow_pickle=False) as archive:
        targets = {name: archive[name] for name in archive.files}
    dims = views["dimensions"]
    size = int(np.prod(dims))
    votes = {}
    seen = set()
    stats = []
    for row in inference["masks"]:
        key = f"{row['view']}:{row['label']}"
        files = views["views"][row["view"]]
        origin = provenance["records"][key]
        if key in seen or not origin["automatic"] or origin["manual_intervention"]:
            raise ValueError("Invalid or repeated automatic prompt.")
        seen.add(key)
        for artifact, digest in ((files["image"], row["image_sha256"]),
                                 (files["visible_voxels"], row["visibility_sha256"]),
                                 (files["camera"], row["camera_sha256"]), (row["mask"], row["mask_sha256"])):
            if sha256_file(root / artifact) != digest:
                raise ValueError("A SAM inference input or output was changed.")
        if row["prompt"] != {k: origin[k] for k in ("box", "points")}:
            raise ValueError("Inference prompt differs from automatic provenance.")
        with np.load(root / files["visible_voxels"], allow_pickle=False) as handle:
            ids = handle["block_index"]
        with Image.open(root / row["mask"]) as image:
            mask = np.asarray(image.convert("L")) > 0
        visible, positive = vote(ids, mask, size)
        target = np.zeros(size, dtype=bool)
        target[targets[row["label"]]-1] = True
        np_visible = int((visible & target).sum())
        np_hit = int((positive & target).sum())
        accepted = np_hit >= 6 and np_hit / max(np_visible, 1) >= .25
        stats.append({"view": row["view"], "candidate": row["label"], "visible": np_visible,
                      "overlap": np_hit, "accepted": accepted, "outside_candidate": int((positive & ~target).sum())})
        if accepted:
            votes.setdefault(row["label"], []).append((row, visible & target, positive & target))
    if seen != provenance["records"].keys():
        raise ValueError("Inference did not cover all recorded prompts.")
    candidates = {key: fuse_votes(rows) for key, rows in votes.items()}
    used_by_types = {}
    for key, (_, _, mask) in candidates.items():
        label = provenance["candidates"][key]["label"]
        used_by_types[label] = used_by_types.get(label, np.zeros(size, dtype=bool)) | mask
    overlap = conflicting_types(used_by_types, size)
    region_folder = root / "voxel_regions"
    region_folder.mkdir(exist_ok=False)
    regions = []
    for key, (visible, positive, selected) in candidates.items():
        indices = np.flatnonzero(selected & ~overlap)
        if len(indices) < 8:
            continue
        region_id = f"SAM_{key}"
        coords = np.column_stack(np.unravel_index(indices, dims))
        file = region_folder / f"{region_id}.npz"
        np.savez_compressed(file, coordinates=coords, direct_coordinates=coords,
                            expanded_coordinates=np.empty((0, 3), dtype=int))
        masks = [{"path": row["mask"], "sha256": row["mask_sha256"], "view": row["view"],
                  "sam_predicted_iou": row["sam_predicted_iou"]}
                 for row, _, support in votes[key] if support[indices].any()]
        regions.append({"region_id": region_id, "geometry_candidate_id": key, **provenance["candidates"][key],
                        "voxel_count": len(indices), "coordinates": str(file.relative_to(root)),
                        "coordinates_sha256": sha256_file(file), "registration_status": "registered",
                        "single_view_voxels": int((visible[indices] == 1).sum()),
                        "multi_view_supported_voxels": int((positive[indices] > 1).sum()),
                        "low_support_voxels": int(((positive > 0) & ~selected).sum()),
                        "unobserved_candidate_voxels": int((visible[targets[key]-1] == 0).sum()),
                        "bbox": [coords.min(axis=0).tolist(), coords.max(axis=0).tolist()],
                        "direct_voxels": len(indices), "expanded_voxels": 0, "masks": masks})
    validation = root / "grounding_validation.json"
    report = {"valid": bool(regions), "grounding_space": "registered_voxel", "per_view": stats,
              "prompt_count": len(seen), "manual_prompt_count": 0, "inference_seconds": inference["runtime_seconds"],
              "inter_type_conflicting_voxels": int(overlap.sum()), "region_count": len(regions),
              "direct_unique_voxels": len(set().union(*(set(np.flatnonzero(mask & ~overlap)) for mask in used_by_types.values()))),
              "occluded_or_unprompted_policy": "no positive or negative evidence",
              "single_view_policy": "geometry-intersected, occupied material patch only",
              "expansion_status": "disabled_without_independent_boundary_validation",
              "independent_ground_truth_iou": None}
    write_json(validation, report)
    if not regions:
        raise ValueError("No geometry-corroborated MobileSAM region survived validation.")
    write_json(root / "grounding_manifest.json", {
        "version": 2, "kind": "registered_voxel_mask", "dimensions": dims,
        **{k: views[k] for k in ("initial_block_data_sha256", "ply_sha256", "coordinate_transform_sha256")},
        "segmentation_sha256": sha256_file(segmentation), "validation_sha256": sha256_file(validation),
        "prompt_provenance_sha256": sha256_file(provenance_file), "views_sha256": sha256_file(view_file),
        "candidate_sha256": sha256_file(root / "prompt_candidates.npz"), "regions": regions,
    })
    print({k: v for k, v in report.items() if k != "per_view"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", required=True, type=Path)
    args = parser.parse_args()
    lift(args.views)


if __name__ == "__main__":
    main()

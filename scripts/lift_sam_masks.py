"""Lift masks through recorded visible voxel IDs only and fuse consistent view votes."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.experiments.artifacts import load_json, write_json
from src.geometry.gaussian_voxelization import sha256_file
from src.minecraft.block_data import BlockData


def vote(ids: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    if ids.shape != mask.shape or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() > size:
        raise ValueError("Invalid raster-to-voxel mapping.")
    visible = np.bincount(ids.ravel(), minlength=size + 1)[1:]
    selected = np.bincount(ids[mask], minlength=size + 1)[1:]
    return visible > 0, (visible > 0) & (selected >= 0.55 * visible)


def lift(root: Path, source: Path) -> dict:
    views = load_json(root / "views.json")
    segmentation = root / "segmentation.json"
    inference = load_json(segmentation)
    expected = {"initial_block_data_sha256": source / "block_data.npz",
                "coordinate_transform_sha256": source / "coordinate_transform.json"}
    for key, path in expected.items():
        if sha256_file(path) != views[key]:
            raise ValueError(f"Mismatched {key}.")
    if load_json(source / "provenance.json")["input_ply_sha256"] != views["ply_sha256"]:
        raise ValueError("Mismatched PLY provenance.")
    data = BlockData.load_npz(source / "block_data.npz")
    size = int(np.prod(data.dimensions))
    occupied = np.zeros(size, dtype=bool)
    occupied[np.ravel_multi_index(data.coordinates.T, data.dimensions)] = True
    by_label = {}
    for row in inference["masks"]:
        files = views["views"][row["view"]]
        for name, digest in (("image", "image_sha256"), ("camera", "camera_sha256"),
                             ("visible_voxels", "visibility_sha256")):
            if sha256_file(root / files[name]) != row[digest]:
                raise ValueError(f"Changed source file for {row['view']}.")
        if sha256_file(root / row["mask"]) != row["mask_sha256"]:
            raise ValueError("Changed inference mask.")
        with np.load(root / files["visible_voxels"], allow_pickle=False) as archive:
            ids = archive["block_index"]
        mask = np.asarray(Image.open(root / row["mask"]).convert("L")) > 0
        visible, positive = vote(ids, mask, size)
        if np.any(visible & ~occupied):
            raise ValueError("Projection contains a voxel outside initial occupancy.")
        by_label.setdefault(row["label"], []).append((row, visible, positive))
    fused = {}
    for label, rows in by_label.items():
        if len({row["view"] for row, _, _ in rows}) != len(rows):
            raise ValueError("Duplicate votes for a label and view.")
        visible = np.sum([seen for _, seen, _ in rows], axis=0)
        positive = np.sum([pos for _, _, pos in rows], axis=0)
        fused[label] = (positive >= 2) & (positive >= 0.6 * visible)
    overlap = np.sum(list(fused.values()), axis=0) > 1
    regions = []
    summaries = []
    folder = root / "voxel_regions"
    folder.mkdir(exist_ok=False)
    for label, selected in fused.items():
        indices = np.flatnonzero(selected & ~overlap)
        coords = np.column_stack(np.unravel_index(indices, data.dimensions))
        rows = [row for row, _, positive in by_label[label] if positive[indices].any()]
        summary = {"region_id": f"SAM_{label}", "label": label, "voxel_count": len(indices),
                   "views": [row["view"] for row in rows], "discarded_overlap": int((selected & overlap).sum()),
                   "bbox": [coords.min(axis=0).tolist(), coords.max(axis=0).tolist()] if len(indices) else None,
                   "registration_status": "registered" if len(rows) >= 2 else "rejected"}
        summaries.append(summary)
        if summary["registration_status"] == "registered":
            target = folder / f"{label}.npz"
            np.savez_compressed(target, coordinates=coords)
            regions.append({**summary, "coordinates": str(target.relative_to(root)),
                            "coordinates_sha256": sha256_file(target),
                            "masks": [{"path": row["mask"], "sha256": row["mask_sha256"],
                                       "view": row["view"], "sam_predicted_iou": row["sam_predicted_iou"]}
                                      for row in rows]})
    report = {"valid": bool(regions), "regions": summaries, "occlusion_policy": "frontmost face only",
              "foreground_pixel_fraction": 0.55, "minimum_positive_views": 2, "positive_view_fraction": 0.6,
              "overlap_policy": "remove all conflicting labels", "ground_truth_mask_iou": None,
              "grounding_space": "voxel", "gaussian_instance_assignment": None}
    validation = root / "grounding_validation.json"
    write_json(validation, report)
    if regions:
        write_json(root / "grounding_manifest.json", {
            "version": 1, "kind": "registered_voxel_mask", "dimensions": list(data.dimensions),
            "initial_block_data_sha256": views["initial_block_data_sha256"], "ply_sha256": views["ply_sha256"],
            "coordinate_transform_sha256": views["coordinate_transform_sha256"],
            "segmentation_sha256": sha256_file(segmentation), "validation_sha256": sha256_file(validation),
            "regions": regions,
        })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    report = lift(args.views, args.source)
    print(report)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

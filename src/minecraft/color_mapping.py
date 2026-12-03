"""Map approximate Gaussian colors to the existing Minecraft block palette."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.geometry.gaussian_voxelization import VoxelData
from src.minecraft.block_data import BlockData


def palette_colors(allowed: dict, mode: str, atlas_path: Path) -> tuple[dict, dict]:
    # Restrict color-only selection to simple blocks understood by the editing Agent.
    colors = {name: entry["rgb"] for name, entry in sorted(allowed.items()) if not entry.get("states")}
    if mode not in {"auto", "objtoschematic", "project"}:
        raise ValueError("palette_source must be auto, objtoschematic or project.")
    if mode == "project" or (mode == "auto" and not atlas_path.is_file()):
        return colors, {"source": "semantic_editing project palette", "atlas_entries": []}
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    if atlas.get("formatVersion") != 3:
        raise ValueError("Expected ObjToSchematic atlas formatVersion 3.")
    reused = []
    for entry in atlas["blocks"]:
        name, color = entry["name"], entry["colour"]
        if name in colors:
            channels = np.array([color[channel] for channel in "rgb"], dtype=float)
            if not ((channels >= 0) & (channels <= 1)).all():
                raise ValueError(f"Invalid ObjToSchematic atlas color for {name}.")
            colors[name] = np.rint(channels * 255).astype(int).tolist()
            reused.append(name)
    if not reused:
        raise ValueError("No existing Minecraft palette entries match the ObjToSchematic atlas.")
    return colors, {"source": "ObjToSchematic atlas with project entries for missing IDs",
                    "atlas_path": str(atlas_path), "atlas_entries": sorted(reused)}


def map_to_blocks(voxels: VoxelData, colors: dict, fallback: str) -> BlockData:
    names = tuple(sorted(colors))
    if fallback not in colors:
        raise ValueError("Unmatched-color fallback must be in the configured palette.")
    samples = np.asarray([colors[name] for name in names], dtype=float) / 255
    if samples.shape != (len(names), 3) or not ((samples >= 0) & (samples <= 1)).all():
        raise ValueError("Minecraft palette colors must be finite RGB triples in [0, 255].")
    indices = np.full(len(voxels.coordinates), names.index(fallback), dtype=np.int32)
    matches = np.flatnonzero(voxels.support > 0)
    tree = cKDTree(samples)
    for start in range(0, len(matches), 16_384):
        batch = matches[start:start + 16_384]
        rgb = voxels.rgb[batch].astype(float)
        # Sorting IDs gives exact ties a stable interpretation across SciPy versions.
        distance, closest = tree.query(rgb, k=min(2, len(names)))
        if len(names) > 1:
            tied = distance[:, 0] == distance[:, 1]
            indices[batch] = closest[:, 0]
            distances = ((rgb[tied, None, :] - samples[None, :, :]) ** 2).sum(axis=2)
            indices[batch[tied]] = distances.argmin(axis=1)
        else:
            indices[batch] = closest
    return BlockData(voxels.coordinates, indices, names, voxels.dims, voxels.transform.offset)

"""Validate 2D prompts and lift their frontmost registered voxel IDs."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from src.experiments.artifacts import load_json, sha256_file, write_json


@dataclass
class RegisteredView:
    pixels: np.ndarray
    camera: dict

    @property
    def dimensions(self):
        return tuple(self.camera["dimensions_xyz"])

    @classmethod
    def load(cls, folder, name):
        path = folder / "renders" / name
        camera = load_json(folder / "cameras" / path.with_suffix(".projection.json").name)
        with np.load(path.with_suffix(".pixels.npz"), allow_pickle=False) as file:
            pixels = file["block_index"]
        if pixels.shape[::-1] != tuple(camera["image_size"]) or pixels.max() > np.prod(camera["dimensions_xyz"]):
            raise ValueError(f"Invalid registered view: {name}")
        return cls(pixels, camera)

    def lift(self, mask):
        if mask.shape != self.pixels.shape:
            raise ValueError("Mask size differs from the registered visibility map.")
        codes = np.unique(self.pixels[mask])
        return set(map(tuple, np.column_stack(np.unravel_index(codes[codes > 0] - 1, self.dimensions)).tolist()))

    def project(self, coords):
        basis = np.asarray(self.camera["basis_xyz"])
        xy = np.asarray(coords) @ basis[:, :2]
        return xy * self.camera["scale"] * self.camera["screen_signs"] + self.camera["pixel_origin"]


def pixel_prompt(box, positive, negative, size):
    width, height = size
    scale = [width - 1, height - 1]
    boundary = (np.asarray(box).reshape(2, 2) * scale).round().astype(int)
    point = (np.asarray(positive) * scale).round().astype(int)
    if np.any(boundary[1] - boundary[0] < 4) or not np.all((point > boundary[0]) & (point < boundary[1])):
        raise ValueError("Normalized box or positive point collapses in renderer pixels.")
    other = [(np.asarray(p) * scale).round().astype(int).tolist() + [0] for p in negative]
    return {"box": boundary.reshape(-1).tolist(), "points": [point.tolist() + [1], *other]}


def bmask(shape, box):
    x0, y0, x1, y1 = box
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


def filter_mask(raw, view, prompt, opening=False):
    """Reject leaks before lifting; SAM confidence is not an acceptance criterion."""
    clipping = bmask(raw.shape, prompt["box"])
    area = int(raw.sum())
    useful = raw & clipping
    if not area or useful.sum() / area < (.82 if opening else .68):
        return None, "mask_leaks_outside_localization"
    if opening and useful.sum() / clipping.sum() > .84:
        return None, "opening_mask_fills_box"
    if any(bool(useful[y, x]) != bool(sign) for x, y, sign in prompt["points"]):
        return None, "mask_disagrees_with_points"
    labels, _ = ndimage.label(useful)
    x, y, _ = prompt["points"][0]
    selected = labels == labels[y, x]
    if not opening and len(view.lift(selected)) < 4:
        return None, "insufficient_visible_surface"
    return selected, None


def surface(view, mask, occupied, role):
    direct = view.lift(mask)
    visible = view.camera["camera_direction"]
    if role.endswith("roof"):
        return {p for p in direct if (p[0], p[1] + 1, p[2]) not in occupied}
    sides = [axis for axis in (0, 2) if visible[axis]]
    result = set()
    for p in direct:
        if any(tuple(n + (int(np.sign(visible[a])) if a == axis else 0) for a, n in enumerate(p))
               not in occupied for axis in sides):
            result.add(p)
    return result


def opening_hypothesis(view, mask, prompt, occupied, kind, *, spatial_scale=None):
    """Infer air only on a supported facade plane of a cardinal registered view."""
    vec = view.camera["camera_direction"]
    axes = [a for a in (0, 2) if vec[a]]
    if len(axes) != 1 or vec[1]:
        return {"reason": "cardinal_view_required", "cells": set(), "frame": set()}
    axis = axes[0]
    sign = int(np.sign(vec[axis]))
    side = 2 - axis
    visible = view.lift(mask)
    box = bmask(mask.shape, prompt["box"])
    depth_tolerance = 1 if spatial_scale is None else spatial_scale.distance(1)
    ring = ndimage.binary_dilation(box, iterations=max(4, round(view.camera["scale"]*depth_tolerance))) & ~box
    frame = view.lift(ring)
    depths, counts = np.unique([p[axis] for p in frame], return_counts=True)
    if len(depths) == 0 or counts.max() < 4:
        return {"reason": "no_supported_facade_plane", "cells": set(), "frame": frame}
    depth = int(depths[counts.argmax()])
    frame = {p for p in frame if abs(p[axis] - depth) <= depth_tolerance}
    wall_plane = np.array([p for p in occupied if p[axis] == depth], dtype=int)
    side_indices = range(max(0, min(p[side] for p in frame) - 1),
                         min(view.dimensions[side], max(p[side] for p in frame) + 2))
    candidates = []
    for i in side_indices:
        for y in range(view.dimensions[1]):
            p = (depth, y, i) if axis == 0 else (i, y, depth)
            candidates.append(p)
    if not candidates or not len(wall_plane):
        return {"reason": "no_supported_facade_plane", "cells": set(), "frame": frame}
    coords = np.rint(view.project(candidates)).astype(int)
    h, w = mask.shape
    cells = set()
    for p, (x, y) in zip(candidates, coords, strict=True):
        if not (0 <= x < w and 0 <= y < h and mask[y, x]) or p in occupied:
            continue
        code = int(view.pixels[y, x])
        if code and (np.unravel_index(code - 1, view.dimensions)[axis] - depth) * sign >= 0:
            continue
        cells.add(p)
    max_air = (56 if spatial_scale is None else spatial_scale.area(56)) if kind == "window" else 32
    if not cells or len(cells) > max_air:
        return {"reason": "missing_or_overlarge_opening_air", "cells": set(), "frame": frame}
    # Require a closed connected jamb/header pattern before an opening can authorize a write.
    low = min(p[1] for p in cells)
    high = max(p[1] for p in cells)
    lo = min(p[side] for p in cells)
    hi = max(p[side] for p in cells)
    def point(s, y, d=depth):
        return (d, y, s) if axis == 0 else (s, y, d)
    jambs = {point(s, y) for y in range(low, high + 1) for s in (lo - 1, hi + 1)}
    header = {point(s, high + 1) for s in range(lo, hi + 1)}
    floor = {point(s, low - 1) for s in range(lo, hi + 1)}
    bounds = jambs | header | floor
    blocked = any(point(p[side], p[1], depth + sign) in occupied for p in cells)
    verified = (not blocked and high > low and all(p in occupied for p in bounds) and len(cells) >= 2
                and (kind != "door" or (len(cells) in {2, 3} and lo == hi
                                        and point(lo, low, depth - sign) not in occupied
                                        and point(lo, low + 1, depth - sign) not in occupied)))
    return {"reason": None if verified else "jamb_header_floor_or_clearance_unverified", "axis": axis,
            "facing": {0: {1: "east", -1: "west"}, 2: {1: "south", -1: "north"}}[axis][sign],
            "plane": depth, "opening_depth": 1, "wall_thickness": None, "cells": cells, "frame": {p for p in bounds if p in occupied},
            "occupied_on_plane": {p for p in visible if p[axis] == depth}, "supports": {p for p in floor if p in occupied},
            "verified": verified}


class SegmentationBackend(Protocol):
    def segment(self, folder: Path, prompts: dict) -> dict: ...


@dataclass
class MobileSAM:
    revision: str

    def segment(self, folder, prompts, *, prompt_source="llm_semantic_localization"):
        if not prompts:
            return {"method": "MobileSAM ViT-T", "masks": [], "runtime_seconds": 0}
        home = Path.home()
        python = Path(os.getenv("R2C_SAM_PYTHON", home / ".venvs/reality2craft-sam/bin/python"))
        source = Path(os.getenv("R2C_SAM_SOURCE", home / f".cache/reality2craft-sam/MobileSAM-{self.revision}"))
        checkpoint = source / "weights/mobile_sam.pt"
        prompt_file = folder / "semantic_prompts.yml"
        prompt_file.write_text(yaml.safe_dump(prompts), encoding="utf-8")
        subprocess.run([str(python), "-m", "scripts.run_sam_segmentation", "--views", str(folder),
                        "--prompts", str(prompt_file), "--checkpoint", str(checkpoint), "--revision",
                        self.revision, "--automatic", "--prompt-source", prompt_source],
                       check=True, env={**os.environ, "PYTHONPATH": str(source), "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
        result = load_json(folder / "segmentation.json")
        for row in result["masks"]:
            if sha256_file(folder / row["mask"]) != row["mask_sha256"]:
                raise ValueError("SAM mask checksum mismatch.")
        return result


def save_binary(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def read_binary(path):
    with Image.open(path) as picture:
        return np.asarray(picture.convert("L")) > 0


def save_grounding(path, rows, masks, openings):
    def values(points):
        return np.asarray(sorted(points), dtype=np.int32).reshape(-1, 3)
    np.savez_compressed(path / "semantic_masks.npz", **{key: values(cells) for key, cells in masks.items()})
    np.savez_compressed(path / "opening_cells.npz", **{key: values(cells) for key, cells in openings.items()})
    write_json(path / "grounding_results.json", rows)

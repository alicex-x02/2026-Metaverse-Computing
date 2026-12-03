"""Sparse center-based development backend and PlayCanvas GPU export integration."""

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.geometry.gaussian_loader import GaussianCloud
from src.geometry.gaussian_preprocessing import UP_ROTATIONS, GridTransform, cpu_grid

PLAYCANVAS_VERSION = "3.13.1"
PLAYCANVAS_COMMIT = "6a750f9a468ec3560a86a37d137d4132f6167938"
PLY_TO_PLAYCANVAS = np.array([-1, -1, 1])
CPU_BACKEND = "numpy-center-cpu-development"
GPU_BACKEND = "playcanvas-splat-transform-gpu-export"


@dataclass
class VoxelData:
    coordinates: np.ndarray
    dims: tuple[int, int, int]
    transform: GridTransform
    rgb: np.ndarray
    support: np.ndarray
    backend: str
    correspondence: tuple[np.ndarray, np.ndarray] | None

    def save(self, path: Path) -> None:
        correspondence = {}
        if self.correspondence is not None:
            correspondence = dict(zip(("gaussian_indices", "voxel_indices"), self.correspondence, strict=True))
        np.savez_compressed(
            path, coordinates=self.coordinates, dimensions=self.dims, rgb=self.rgb,
            rgb_valid=self.support > 0, occupancy=np.ones(len(self.coordinates), dtype=bool),
            support=self.support, raw_origin=self.transform.inverse(np.zeros(3)),
            pitch=self.transform.pitch, raw_to_grid=self.transform.matrix, offset=self.transform.offset,
            backend=self.backend, **correspondence,
        )


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _aggregate(cloud: GaussianCloud, indices: np.ndarray, slots: np.ndarray, num_voxels: int
               ) -> tuple[np.ndarray, np.ndarray]:
    weights = cloud.alpha[indices]
    support = np.bincount(slots, minlength=num_voxels)
    totals = np.bincount(slots, weights=weights, minlength=num_voxels)
    colors = np.empty((num_voxels, 3), dtype=np.float32)
    for axis in range(3):
        channel = cloud.rgb[indices, axis]
        sums = np.bincount(slots, weights=weights * channel, minlength=num_voxels)
        unweighted = np.bincount(slots, weights=channel, minlength=num_voxels)
        colors[:, axis] = unweighted / np.maximum(support, 1)
        np.divide(sums, totals, out=colors[:, axis], where=totals > 0)
    return colors, support


def cpu_voxelize(cloud: GaussianCloud, indices: np.ndarray, *, up_axis: str, units: str, resolution: int,
                 offset: tuple[int, int, int], max_voxels: int, correspondence: bool = False) -> VoxelData:
    oriented = cloud.positions[indices] @ np.asarray(UP_ROTATIONS[up_axis]).T
    origin, pitch, dims = cpu_grid(oriented, resolution)
    cells = np.floor((oriented - origin) / pitch).astype(np.int32)
    # Include selected centers sitting exactly at the global upper edge.
    np.minimum(cells, dims - 1, out=cells)
    coordinates, slots = np.unique(cells, axis=0, return_inverse=True)
    if len(coordinates) > max_voxels:
        raise ValueError("Occupied voxel count exceeds configured max_voxels.")
    rgb, support = _aggregate(cloud, indices, slots, len(coordinates))
    transform = GridTransform(up_axis, units, pitch, origin, offset)
    return VoxelData(coordinates, tuple(map(int, dims)), transform, rgb, support, CPU_BACKEND,
                     (indices, slots) if correspondence else None)


def read_playcanvas_octree(path: Path, max_voxels: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Read SplatTransform v1.1 occupied XYZ offsets, PlayCanvas grid min and pitch."""
    if path.stat().st_size > 65_536:
        raise ValueError("PlayCanvas JSON exceeds 64 KiB.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("version") != "1.1" or meta.get("leafSize") != 4:
        raise ValueError("Expected SplatTransform v1.1 occupancy with leafSize 4.")
    pitch = float(meta["voxelResolution"])
    origin = np.asarray(meta["gridBounds"]["min"], dtype=float)
    maximum = np.asarray(meta["gridBounds"]["max"], dtype=float)
    depth, nodes_count, leaf_words = (meta[key] for key in ("treeDepth", "nodeCount", "leafDataCount"))
    if (not 0 < pitch < float("inf") or origin.shape != (3,) or maximum.shape != (3,)
            or not np.isfinite([origin, maximum]).all()
            or any(type(value) is not int for value in (depth, nodes_count, leaf_words))
            or not 1 <= depth <= 15 or not 0 < nodes_count <= 2 * max_voxels
            or not 0 <= leaf_words <= 2 * max_voxels or leaf_words % 2):
        raise ValueError("Invalid or oversized PlayCanvas octree metadata.")
    dims = (maximum - origin) / pitch
    rounded = np.rint(dims)
    if (not np.allclose(rounded, dims, atol=1e-4, rtol=0) or np.any(rounded <= 0)
            or np.any(rounded > (4 << depth)) or np.any(rounded % 4)):
        raise ValueError("PlayCanvas grid bounds do not describe aligned voxel blocks.")
    dims = rounded.astype(np.int32)
    binary = path.with_suffix(".bin")
    if binary.stat().st_size != 4 * (nodes_count + leaf_words):
        raise ValueError("PlayCanvas binary length disagrees with metadata.")
    payload = np.fromfile(binary, dtype="<u4")
    nodes, leaves = payload[:nodes_count], payload[nodes_count:]
    seen, seen_leaves = bytearray(nodes_count), bytearray(leaf_words // 2)
    occupied = []
    count = 0
    interiors = mixed = 0
    stack = [(0, depth, np.zeros(3, dtype=np.int32))]
    while stack:
        index, level, start = stack.pop()
        if index >= nodes_count or seen[index] or np.any(start >= dims):
            raise ValueError("Invalid PlayCanvas octree node reference or bounds.")
        seen[index] = 1
        value = int(nodes[index])
        child_mask, base = value >> 24, value & 0xFFFFFF
        if value == 0xFF000000:
            size = 4 << level
            if np.any(start + size > dims):
                raise ValueError("Solid PlayCanvas leaf extends beyond grid bounds.")
            count += size ** 3
            if count > max_voxels:
                raise ValueError("PlayCanvas expanded occupancy exceeds max_voxels.")
            occupied.append(np.indices((size, size, size), dtype=np.int32).reshape(3, -1).T + start)
        elif child_mask:
            if not level or base <= index:
                raise ValueError("Invalid PlayCanvas interior node.")
            interiors += 1
            step = 4 << (level - 1)
            for octant in range(8):
                if child_mask & (1 << octant):
                    delta = np.array([octant & 1, (octant >> 1) & 1, octant >> 2], dtype=np.int32)
                    stack.append((base, level - 1, start + delta * step))
                    base += 1
        else:
            if level or base >= len(seen_leaves) or seen_leaves[base]:
                raise ValueError("Invalid PlayCanvas mixed leaf reference.")
            mixed += 1
            seen_leaves[base] = 1
            mask = int(leaves[2 * base]) | (int(leaves[2 * base + 1]) << 32)
            if not mask or mask == (1 << 64) - 1:
                raise ValueError("Invalid PlayCanvas mixed leaf occupancy.")
            count += mask.bit_count()
            if count > max_voxels:
                raise ValueError("PlayCanvas expanded occupancy exceeds max_voxels.")
            cells = [[bit & 3, (bit >> 2) & 3, bit >> 4] for bit in range(64) if mask & (1 << bit)]
            occupied.append(np.asarray(cells, dtype=np.int32) + start)
    if (not all(seen) or not all(seen_leaves) or not occupied
            or interiors != meta.get("numInteriorNodes") or mixed != meta.get("numMixedLeaves")):
        raise ValueError("PlayCanvas octree counts disagree with decoded occupancy.")
    return np.concatenate(occupied), origin, pitch


def gpu_voxelize(cloud: GaussianCloud, indices: np.ndarray, *, directory: Path, source_sha256: str,
                 up_axis: str, units: str, resolution: int, offset: tuple[int, int, int],
                 max_voxels: int, roi: list | None, correspondence: bool = False) -> VoxelData:
    manifest_path = directory / "export.json"
    if manifest_path.stat().st_size > 65_536:
        raise ValueError("GPU export sidecar exceeds 64 KiB.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), dict):
        raise TypeError("GPU export sidecar must contain a SHA-256 object.")
    expected = {"tool": "playcanvas-splat-transform", "tool_version": PLAYCANVAS_VERSION,
                "raw_ply_sha256": source_sha256, "resolution": resolution,
                "source_frame": "untransformed-graphdeco-ply"}
    if not all(manifest.get(key) == value for key, value in expected.items()):
        raise ValueError("GPU export sidecar disagrees with source SHA-256, frame, tool version or resolution.")
    occupancy = directory / "scene.voxel.json"
    if occupancy.with_suffix(".bin").stat().st_size > 16 * max_voxels:
        raise ValueError("GPU export binary exceeds the configured octree budget.")
    for filename in ("scene.voxel.json", "scene.voxel.bin"):
        if sha256_file(directory / filename) != manifest.get("sha256", {}).get(filename):
            raise ValueError(f"GPU export checksum mismatch for {filename}.")
    coords, pc_origin, pitch = read_playcanvas_octree(occupancy, max_voxels)
    rotation = np.asarray(UP_ROTATIONS[up_axis])
    orientation = rotation * PLY_TO_PLAYCANVAS
    if roi is not None:
        raw = (pc_origin + (coords + 0.5) * pitch) * PLY_TO_PLAYCANVAS
        low, high = np.asarray(roi)
        coords = coords[((raw >= low) & (raw <= high)).all(axis=1)]
    if not len(coords):
        raise ValueError("GPU occupancy has no voxels inside the selected ROI.")
    rotated_indices = coords @ orientation.T
    tight_minimum = rotated_indices.min(axis=0)
    origin = orientation @ pc_origin + (tight_minimum + (orientation.sum(axis=1) - 1) / 2) * pitch
    coordinates = rotated_indices - tight_minimum
    dims = tuple(map(int, coordinates.max(axis=0) + 1))
    if max(dims) > resolution:
        raise ValueError(f"GPU occupied grid {dims} exceeds the {resolution}-block budget; increase export pitch or crop.")
    transform = GridTransform(up_axis, units, pitch, origin, offset)
    occupied_keys = np.ravel_multi_index(coordinates.T, dims)
    order = np.argsort(occupied_keys)
    coordinates, occupied_keys = coordinates[order].astype(np.int32), occupied_keys[order]
    continuous = transform.forward(cloud.positions[indices])
    in_bounds = ((continuous >= 0) & (continuous < dims)).all(axis=1)
    cells = np.floor(continuous[in_bounds]).astype(np.int32)
    keys = np.ravel_multi_index(cells.T, dims)
    slots = np.searchsorted(occupied_keys, keys).clip(max=len(occupied_keys) - 1)
    matches = occupied_keys[slots] == keys
    hits, slots = indices[in_bounds][matches], slots[matches]
    rgb, support = _aggregate(cloud, hits, slots, len(coordinates))
    return VoxelData(coordinates, dims, transform, rgb, support, GPU_BACKEND,
                     (hits, slots) if correspondence else None)


def export_on_gpu(executable: str, source: Path, directory: Path, resolution: int, pitch: float,
                  opacity: float = 0.1, gpu: int = 0) -> None:
    """Explicit headless GPU-host operation for the reviewed SplatTransform release."""
    if not 0 < pitch < float("inf") or not 0 <= opacity <= 1 or gpu < 0:
        raise ValueError("GPU export needs positive pitch, opacity in [0, 1] and a GPU index.")
    before = sha256_file(source)
    version = subprocess.run([executable, "--version"], check=True, text=True, capture_output=True)
    banner = version.stdout + version.stderr
    if not re.search(rf"splat-transform v{re.escape(PLAYCANVAS_VERSION)}\s", banner):
        raise ValueError(f"Expected SplatTransform {PLAYCANVAS_VERSION}. Check the executable version.")
    if directory.exists():
        raise FileExistsError(f"GPU export already exists: {directory}.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary)
        subprocess.run([executable, "--gpu", str(gpu), "--voxel-size", str(pitch), "--voxel-opacity", str(opacity),
                        str(source), str(staged / "scene.voxel.json")], check=True)
        if before != sha256_file(source):
            raise ValueError("PLY changed while the GPU export was running.")
        hashes = {name: sha256_file(staged / name) for name in ("scene.voxel.json", "scene.voxel.bin")}
        (staged / "export.json").write_text(json.dumps({
            "tool": "playcanvas-splat-transform", "tool_version": PLAYCANVAS_VERSION,
            "source_frame": "untransformed-graphdeco-ply", "raw_ply_sha256": before,
            "resolution": resolution, "voxel_pitch": pitch, "voxel_opacity": opacity, "sha256": hashes,
        }, indent=2) + "\n", encoding="utf-8")
        staged.rename(directory)

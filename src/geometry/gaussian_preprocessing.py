"""Explicit scene orientation, filtering and reversible voxel-grid transforms."""

from dataclasses import dataclass

import numpy as np

from src.geometry.gaussian_loader import GaussianCloud

# Proper rotations. For horizontal axes use a quarter turn toward +Y.
UP_ROTATIONS = {
    "+X": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "-X": ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    "+Y": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "-Y": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "+Z": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "-Z": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
}


@dataclass
class GridTransform:
    up_axis: str
    units: str
    pitch: float
    oriented_origin: np.ndarray
    offset: tuple[int, int, int]

    @property
    def rotation(self) -> np.ndarray:
        return np.asarray(UP_ROTATIONS[self.up_axis], dtype=float)

    @property
    def matrix(self) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = self.rotation / self.pitch
        result[:3, 3] = -self.oriented_origin / self.pitch
        return result

    def forward(self, raw: np.ndarray) -> np.ndarray:
        return (raw @ self.rotation.T - self.oriented_origin) / self.pitch

    def inverse(self, grid: np.ndarray) -> np.ndarray:
        return (grid * self.pitch + self.oriented_origin) @ self.rotation

    def metadata(self) -> dict:
        return {
            "up_axis": self.up_axis, "minecraft_up_axis": "+Y", "units": self.units,
            "voxel_pitch": self.pitch, "oriented_origin": self.oriented_origin.tolist(),
            "raw_origin": self.inverse(np.zeros(3)).tolist(), "minecraft_offset": list(self.offset),
            "raw_to_grid": self.matrix.tolist(), "grid_to_raw": np.linalg.inv(self.matrix).tolist(),
            "convention": "Column-vector matrices map to continuous XYZ voxel-edge coordinates. "
                          "Voxel centers are integer indices plus 0.5; add offset for Minecraft world coordinates.",
        }


def point_selection(cloud: GaussianCloud, options: dict) -> tuple[np.ndarray, dict]:
    minimum_alpha = float(options.get("min_alpha", 0))
    max_scale = options.get("max_scale")
    roi = options.get("roi")
    if not 0 <= minimum_alpha <= 1:
        raise ValueError("min_alpha must be between 0 and 1.")
    keep = cloud.alpha >= minimum_alpha
    counts = {"original": len(keep), "after_opacity": int(keep.sum())}
    if max_scale is not None:
        if not np.isfinite(max_scale) or max_scale <= 0:
            raise ValueError("max_scale must be positive and finite.")
        keep &= (cloud.scales <= max_scale).all(axis=1)
    counts["after_scale"] = int(keep.sum())
    if roi is not None:
        bounds = np.asarray(roi, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
            raise ValueError("ROI must be finite raw XYZ [[min_x,min_y,min_z],[max_x,max_y,max_z]].")
        keep &= ((cloud.positions >= bounds[0]) & (cloud.positions <= bounds[1])).all(axis=1)
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError("No Gaussians remain after opacity, scale and ROI filtering.")
    counts["selected"] = len(indices)
    return indices, counts


def cpu_grid(oriented: np.ndarray, resolution: int) -> tuple[np.ndarray, float, np.ndarray]:
    origin = oriented.min(axis=0)
    extent = oriented.max(axis=0) - origin
    pitch = float(extent.max()) / resolution
    if not np.isfinite(pitch) or pitch <= 0 or not np.isfinite(1.0 / pitch):
        raise ValueError("Selected Gaussian centers need a nonzero, representable spatial extent.")
    dimensions = np.clip(np.ceil(extent / pitch), 1, resolution).astype(np.int32)
    return origin, pitch, dimensions


def resolve_orientation(args_axis: str | None, config: dict, coordinates: dict) -> tuple[str, str, str]:
    choices = [("CLI", args_axis), ("coordinate_system.json", coordinates.get("up_axis")),
               ("config", config.get("up_axis"))]
    for source, axis in choices:
        if axis is not None:
            if axis not in UP_ROTATIONS:
                raise ValueError(f"Invalid up-axis {axis!r} from {source}.")
            return axis, coordinates.get("units") or "relative scene units", source
    raise ValueError("Up-axis is unverified. Inspect raw views, then set coordinate_system.json up_axis or --up-axis.")

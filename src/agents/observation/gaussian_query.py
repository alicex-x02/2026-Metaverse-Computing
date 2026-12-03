"""Region summaries over Gaussian centers, with explicit correspondence provenance."""

from pathlib import Path

import numpy as np

from src.geometry.gaussian_loader import load_gaussians


class GaussianQuery:
    def __init__(self, ply: Path, transform: dict, dimensions: tuple[int, int, int],
                 correspondence: Path | None = None):
        self.ply, self.transform, self.dimensions = ply, transform, dimensions
        self.correspondence = correspondence
        self.cloud = None

    def _load(self) -> None:
        self.cloud = load_gaussians(self.ply)
        self.mode = "approximate_coordinate_transform"
        matrix = np.asarray(self.transform["raw_to_grid"])
        positions = self.cloud.positions @ matrix[:3, :3].T + matrix[:3, 3]
        valid = ((positions >= -1e-8) & (positions <= self.dimensions)).all(axis=1)
        self.indices = np.flatnonzero(valid)
        self.coords = np.floor(positions[valid]).clip(0, np.asarray(self.dimensions) - 1).astype(np.int32)
        if self.correspondence is not None and self.correspondence.is_file():
            with np.load(self.correspondence, allow_pickle=False) as data:
                if {"gaussian_indices", "voxel_indices"} <= set(data.files):
                    indices, voxels = data["gaussian_indices"], data["voxel_indices"]
                    if (indices.ndim != 1 or indices.shape != voxels.shape or indices.dtype.kind not in "iu"
                            or voxels.dtype.kind not in "iu" or not np.allclose(data["raw_to_grid"], matrix)
                            or np.any((indices < 0) | (indices >= len(self.cloud.positions)))
                            or np.any((voxels < 0) | (voxels >= len(data["coordinates"])))):
                        raise ValueError("Stored Gaussian correspondence does not fit the source frame.")
                    self.indices, self.coords = indices, data["coordinates"][voxels]
                    self.mode = "stored_correspondence"
        self.voxel_keys = np.ravel_multi_index(self.coords.T, self.dimensions)

    def query(self, cells: set) -> dict:
        if not self.transform.get("raw_to_grid") or not self.ply.is_file():
            return {"status": "unavailable", "count": None}
        if self.cloud is None:
            self._load()
        keys = np.ravel_multi_index(np.asarray(sorted(cells)).T, self.dimensions)
        idx = self.indices[np.isin(self.voxel_keys, keys)]
        result = {"status": self.mode, "count": len(idx), "centers_per_selected_cell": len(idx) / max(1, len(keys))}
        if len(idx):
            def summary(array):
                subset = array[idx]
                return {"min": subset.min(axis=0).tolist(), "max": subset.max(axis=0).tolist(),
                        "mean": subset.mean(axis=0).tolist()}
            result.update(rgb=summary(self.cloud.rgb), opacity=summary(self.cloud.alpha), scale=summary(self.cloud.scales),
                          raw_bounds=self.cloud.positions[idx].min(axis=0).tolist(),
                          raw_bounds_max=self.cloud.positions[idx].max(axis=0).tolist())
        return result

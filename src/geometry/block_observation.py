"""Deterministic geometry queries for an occupied Minecraft block volume."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import ndimage

from src.minecraft.block_data import BlockData

AXES = {"x": 0, "y": 1, "z": 2}
NORMALS = ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))


class GeometrySource(Protocol):
    def blocks(self) -> BlockData: ...

    def provenance(self) -> dict: ...


@dataclass
class BlockGeometry:
    data: BlockData

    def __post_init__(self) -> None:
        coords = self.data.coordinates
        if (coords.ndim != 2 or coords.shape[1] != 3 or not np.issubdtype(coords.dtype, np.integer)
                or np.any(coords < 0) or np.any(coords >= self.data.dimensions)):
            raise ValueError("Block coordinates do not fit the local volume.")
        self.occupied = np.zeros(self.data.dimensions, dtype=bool)
        self.occupied[tuple(self.data.coordinates.T)] = True
        if not self.occupied.any() or self.occupied.sum() != len(self.data.coordinates):
            raise ValueError("Expected unique occupied blocks in the source volume.")
        self.envelope = ndimage.binary_fill_holes(self.occupied)
        self.outside = np.pad(~self.envelope, 1, constant_values=True)
        positions = self.data.coordinates + 1
        faces = []
        for axis, direction in NORMALS:
            neighbor = positions.copy()
            neighbor[:, axis] += direction
            faces.append(self.outside[tuple(neighbor.T)])
        self.faces = np.column_stack(faces)
        self.surface = np.zeros_like(self.occupied)
        self.surface[tuple(self.data.coordinates[self.faces.any(axis=1)].T)] = True
        self.interior_air = self.envelope & ~self.occupied

    def section(self, axis: str, index: int) -> np.ndarray:
        dimension = AXES[axis]
        if not 0 <= index < self.data.dimensions[dimension]:
            raise ValueError("Section index outside the volume.")
        return self.occupied.take(index, axis=dimension)

    def summary(self) -> dict:
        _, count = ndimage.label(self.occupied)
        return {
            "dimensions": self.data.dimensions, "offset": self.data.offset,
            "bounding_box": bounding_box(self.data.coordinates), "block_count": int(self.occupied.sum()),
            "exterior_count": int(self.surface.sum()), "closed_interior_air": int(self.interior_air.sum()),
            "connected_components": count, "materials": self.data.material_distribution(),
        }

    def candidates(self, *, refine: bool = False) -> list[tuple[str, np.ndarray, str]]:
        """Partition surface blocks into non-overlapping, geometry-derived candidates."""
        coords = self.data.coordinates
        assigned = np.zeros(len(coords), dtype=bool)
        height = coords[:, 1]
        minimum, maximum = int(height.min()), int(height.max())
        low = minimum + max(0, (maximum - minimum) // 10)
        high = minimum + (maximum - minimum) * 2 // 3
        sides = self.faces[:, [0, 1, 4, 5]]
        choices = [
            ("base_surface", (height <= low) & self.faces.any(axis=1), "near the lowest occupied layer"),
            ("upper_surface", self.faces[:, 3] & (height >= high), "upward-facing upper third"),
            ("upward_surface", self.faces[:, 3], "upward-facing exterior"),
        ]
        if refine:
            choices[1:1] = self.roof_patches(minimum, maximum, low)
        for column, name in enumerate(("wall_neg_x", "wall_pos_x", "wall_neg_z", "wall_pos_z")):
            choices.append((name, sides[:, column], "side facing exterior air"))
        choices.append(("underside", self.faces[:, 2], "downward-facing exterior"))
        regions = []
        for kind, selection, evidence in choices:
            selection = selection & ~assigned
            if selection.any():
                regions.append((kind, coords[selection], evidence))
                assigned |= selection
        # Holes in the orthographic silhouette are hypotheses, with air-only coordinates.
        for axis, name in ((0, "opening_x"), (2, "opening_z")):
            silhouette = self.occupied.any(axis=axis)
            holes = ndimage.binary_fill_holes(silhouette) & ~silhouette
            if holes.any():
                seed = np.argwhere(holes)
                depths = np.full(len(seed), self.data.dimensions[axis] // 2)
                regions.append((name, np.insert(seed, axis, depths, axis=1),
                                "silhouette gap represented at mid-depth; depth and purpose unverified"))
        return regions

    def roof_patches(self, minimum: int, maximum: int, low: int) -> list[tuple[str, np.ndarray, str]]:
        """Isolate high exterior components and broad constant-height top surfaces."""
        x, y, z = self.data.coordinates.T
        levels = np.arange(self.data.dimensions[1])[None, :, None]
        top = np.where(self.occupied, levels, -1).max(axis=1)
        patches = []
        cap_start = minimum + (maximum - minimum) * 3 // 4
        if cap_start > low:
            cap = self.surface & (levels >= cap_start)
            components, count = ndimage.label(cap, structure=ndimage.generate_binary_structure(3, 2))
            sizes = np.bincount(components.ravel())
            order = sorted(range(1, count + 1), key=lambda i: -sizes[i])[:2]
            patches.extend(("raised_cap", components[x, y, z] == i,
                            f"Connected exterior component at Y >= {cap_start}; material is unknown")
                           for i in order if sizes[i] >= 8)
        minimum_area = max(8, int((top >= 0).sum()) // 20)
        plateaus = []
        for level in np.unique(top[top > low]):
            components, count = ndimage.label(top == level)
            sizes = np.bincount(components.ravel())
            for index in range(1, count + 1):
                if sizes[index] >= minimum_area:
                    plateaus.append((sizes[index], int(level), components[x, z] == index))
        for _, level, component in sorted(plateaus, key=lambda item: -item[0])[:3]:
            patches.append(("roof_plateau", component & (y == level) & self.faces[:, 3],
                            f"Connected topmost horizontal patch at Y={level}; material is unknown"))
        return patches


def bounding_box(coords: np.ndarray) -> dict:
    return {"min": coords.min(axis=0).tolist(), "max": coords.max(axis=0).tolist()}

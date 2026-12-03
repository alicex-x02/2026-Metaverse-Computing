"""Coordinate-aware semantic grounding contract."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from src.minecraft.block_data import BlockData


@dataclass
class GroundingInput:
    images: tuple[Path, ...]
    gaussian_ply: Path
    cameras: Path | None
    coordinate_transform: dict
    semantic_labels: tuple[str, ...]
    initial: BlockData
    initial_hash: str
    gaussian_to_voxel: dict[int, tuple[int, int, int]] | None = None


@dataclass
class GroundedRegion:
    region_id: str
    label: str
    mask_paths: tuple[Path, ...]
    gaussian_indices: np.ndarray
    voxel_coordinates: np.ndarray
    confidence: float | None
    evidence: dict
    registration_status: Literal["unverified", "registered", "rejected"]
    initial_hash: str

    def check_registration(self, context: GroundingInput, gaussian_count: int) -> None:
        """Validate indices and local coordinates before a region can be used by tools."""
        if self.registration_status != "registered" or self.initial_hash != context.initial_hash:
            raise ValueError("Region has no registration for this initial artifact.")
        if (self.gaussian_indices.ndim != 1 or self.gaussian_indices.dtype.kind not in "iu"
                or np.any((self.gaussian_indices < 0) | (self.gaussian_indices >= gaussian_count))):
            raise ValueError("Grounding contains invalid Gaussian indices.")
        coords = self.voxel_coordinates
        if (coords.ndim != 2 or coords.shape[1] != 3 or coords.dtype.kind not in "iu"
                or np.any((coords < 0) | (coords >= context.initial.dimensions))):
            raise ValueError("Grounding contains invalid Minecraft local coordinates.")
        if context.gaussian_to_voxel is None:
            raise ValueError("Grounding registration requires an independently recorded Gaussian-to-voxel mapping.")
        mapped = {context.gaussian_to_voxel.get(int(index)) for index in self.gaussian_indices}
        declared = {tuple(row) for row in coords}
        if None in mapped or mapped != declared:
            raise ValueError("Grounding voxels do not match the referenced Gaussian indices.")


class GroundingProvider(ABC):
    @abstractmethod
    def ground(self, context: GroundingInput) -> list[GroundedRegion]:
        """Return regions tied to the supplied source and initial voxel frame."""

"""Evaluate world-coordinate block changes and common offline validation."""

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from src.experiments.artifacts import block_equivalent
from src.minecraft.block_data import AIR, BlockData, read_schematic, split_block_state

FUTURE_METRICS = {
    "semantic_component_accuracy": None, "material_accuracy_against_reference": None,
    "region_grounding_iou": None, "exterior_preservation": None, "ground_truth_geometry_similarity": None,
    "interior_reachability": None, "minecraft_in_game": "not_tested",
}


def check_geometry(data: BlockData) -> None:
    coords, indices = data.coordinates, data.palette_indices
    if (len(data.dimensions) != 3 or any(size < 1 or size > 128 for size in data.dimensions)
            or coords.ndim != 2 or coords.shape[1] != 3 or coords.dtype.kind not in "iu"
            or np.any((coords < 0) | (coords >= data.dimensions))):
        raise ValueError("Final block coordinates are outside the configured experiment grid.")
    if (indices.shape != (len(coords),) or indices.dtype.kind not in "iu"
            or np.any((indices < 0) | (indices >= len(data.palette)))):
        raise ValueError("Final block palette indices are invalid.")
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Final block data contains duplicate positions.")


def common_validation(data: BlockData, destination, allowed: set[str], *, known_initial: BlockData) -> dict:
    """Check the persisted build against the model and its configured palette."""
    legacy_ids = {split_block_state(key)[0] for key in known_initial.palette}
    allowed = allowed | legacy_ids
    used = {split_block_state(data.palette[int(index)])[0] for index in np.unique(data.palette_indices)}
    okay = not (used - allowed or used & AIR)
    npz = block_equivalent(data, BlockData.load_npz(destination / "block_data.npz"))
    schematic = block_equivalent(data, read_schematic(destination / "building.schem"))
    return {"valid": okay and npz and schematic, "npz_roundtrip": npz, "schematic_roundtrip": schematic,
            "invalid_configured_block_ids": sorted((used - allowed) | (used & AIR)), "minecraft_in_game": "not_tested"}


def evaluate(initial: BlockData, final: BlockData) -> dict:
    before, after = initial.to_mock_world().blocks, final.to_mock_world().blocks
    shared = before.keys() & after.keys()
    grid = np.zeros(final.dimensions, dtype=bool)
    grid[tuple(final.coordinates.T)] = True
    components, count = label(grid, structure=generate_binary_structure(3, 1))
    sizes = np.bincount(components.ravel(), minlength=1)[1:]
    return {
        "initial_block_count": len(before), "final_block_count": len(after),
        "added_blocks": len(after.keys() - before.keys()), "removed_blocks": len(before.keys() - after.keys()),
        "material_changes": sum(before[position] != after[position] for position in shared),
        "occupancy_iou_against_initial": len(shared) / len(before.keys() | after.keys()) if before or after else 1.0,
        "connected_component_count": count, "connectivity": 6,
        "isolated_block_ratio": int(np.count_nonzero(sizes == 1)) / max(1, len(after)),
        "largest_connected_component_ratio": int(sizes.max(initial=0)) / max(1, len(after)),
        "material_distribution": final.material_distribution(), **FUTURE_METRICS,
    }

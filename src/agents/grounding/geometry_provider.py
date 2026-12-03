"""Geometry-derived candidates with explicit limits on semantic registration."""

import numpy as np
from scipy import ndimage

from src.agents.editing_tools import make_candidates
from src.agents.functional_tools import Patch
from src.geometry.block_observation import BlockGeometry
from src.minecraft.block_data import BlockData
from src.minecraft.functional_blocks import DIRECTIONS, kind, opposite, shift
from src.minecraft.interior import interior_mask


def cells(coords) -> set:
    return {tuple(map(int, row)) for row in coords}


def geometry_candidates(data: BlockData) -> dict[str, Patch]:
    geometry = BlockGeometry(data)
    regions, masks = make_candidates(geometry, refine=True)
    candidates = {}
    for region in regions:
        name = region.candidate_kind
        if name.startswith("opening_"):
            continue  # Legacy silhouette holes have an unverified depth.
        label = ("roof" if name in {"raised_cap", "roof_plateau", "upper_surface", "upward_surface"}
                 else "foundation" if name == "base_surface" else "wall" if name.startswith("wall_") else "unknown")
        candidates[region.region_id] = Patch(cells(masks[region.region_id]), label, label)
    info = interior_mask(data)
    if info.removal.any():
        candidates["I001"] = Patch(cells(np.argwhere(info.removal)), "interior", "interior", 1.0,
                                   ("closed_or_solid_geometry_and_protected_shell",))
    floor = info.floor_y
    if 0 < floor < data.dimensions[1] - 2:
        support = geometry.occupied[:, floor - 1, :]
        clearance = ~geometry.occupied[:, floor:floor + 3, :].any(axis=1)
        area = info.core[:, floor + 1, :] & support & clearance
        if area.any():
            candidates["I002"] = Patch({(int(x), floor, int(z)) for x, z in np.argwhere(area)}, "floor", "floor",
                                       1.0, ("single_layer_supported_within_existing_interior",))
    labels, _ = ndimage.label(geometry.occupied)
    sizes = np.bincount(labels.ravel())
    isolated = np.argwhere((labels > 0) & (sizes[labels] == 1))
    if len(isolated):
        candidates["F001"] = Patch(cells(isolated), "isolated", "isolated")
    neighbor_count = ndimage.convolve(geometry.occupied.astype(np.uint8), ndimage.generate_binary_structure(3, 1),
                                     mode="constant", cval=0)
    gaps = np.argwhere(~geometry.occupied & (neighbor_count >= 5))
    for index, row in enumerate(gaps[:8], 1):
        p = tuple(map(int, row))
        if not info.core[p]:
            candidates[f"G{index:03d}"] = Patch({p}, "small_gap", "wall")
    # Existing glass is only a hypothesis; it can be a roof color, not a window.
    glass = np.zeros_like(geometry.occupied)
    for pos, index in zip(data.coordinates, data.palette_indices, strict=True):
        if kind(data.palette[int(index)]) == "minecraft:glass" and geometry.surface[tuple(pos)]:
            glass[tuple(pos)] = True
    components, count = ndimage.label(glass)
    sizes = np.bincount(components.ravel())
    for number in sorted(range(1, count + 1), key=lambda i: -sizes[i])[:6]:
        pts = np.argwhere(components == number)
        span = np.ptp(pts, axis=0)
        if len(pts) >= 2 and span[1] >= 1 and min(span[0], span[2]) == 0:
            candidates[f"W{number:03d}"] = Patch(cells(pts), "window", "window")
    # Two clear opening cells at the ground-level edge, with a frame and a backed interior.
    occupied = cells(data.coordinates)
    floor, height = info.floor_y + 1, data.dimensions[1]
    door_index = 0
    if floor + 2 < height and info.core.any():
        for x, z in np.argwhere(geometry.occupied[:, floor - 1, :]):
            p = (int(x), floor, int(z))
            q = shift(p, (0, 1, 0))
            if p in occupied or q in occupied or shift(q, (0, 1, 0)) not in occupied:
                continue
            for direction, (dx, _, dz) in DIRECTIONS.items():
                side = (dz, 0, dx)
                if not all(shift(k, s) in occupied for k in (p, q) for s in (side, (-side[0], 0, -side[2]))):
                    continue
                inside = shift(p, (dx, 0, dz))
                outside = shift(p, (-dx, 0, -dz))
                if (all(0 <= a < b for a, b in zip(inside, data.dimensions, strict=True))
                        and info.core[inside] and outside not in occupied):
                    door_index += 1
                    candidates[f"D{door_index:03d}"] = Patch({p, q}, "door", "door", facing=opposite(direction))
                    break
            if door_index >= 8:
                break
    return candidates


def ground(regions: dict[str, Patch], alignments, image_ids: set[str], components: set[str],
           voxel_view_ids: set[str] | None = None) -> list[dict]:
    results = []
    seen = set()
    for alignment in alignments:
        entry = alignment.model_dump(mode="json")
        for region_id in alignment.region_ids:
            patch = regions.get(region_id)
            allowed = patch is not None and (
                patch.label == alignment.component or (patch.kind == "roof" and alignment.component in {"tower", "roof"})
            )
            evidence = set(alignment.supporting_image_ids)
            valid = (allowed and region_id not in seen and alignment.component in components
                     and alignment.status == "inferred" and bool(evidence & image_ids)
                     and evidence <= image_ids | (voxel_view_ids or set()))
            if valid:
                patch.label = alignment.component
                patch.confidence = alignment.confidence
                patch.evidence = tuple(sorted(evidence))
                seen.add(region_id)
            status = "unresolved"
            if valid:
                status = "registered_voxel_mask" if patch.registered_mask else "geometry_inferred"
            results.append({**entry, "region_id": region_id, "registration_status": status})
    return results

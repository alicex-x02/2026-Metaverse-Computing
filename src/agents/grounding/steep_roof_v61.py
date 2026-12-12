"""Bounded steep roof grounding using a tower's locally tapering exterior."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.agents.grounding.canonicalization_v6 import (
    SURFACE_NEIGHBORS,
    array_mask,
    reachable,
)
from src.geometry.block_observation import BlockGeometry
from src.geometry.spatial_scale import NATIVE_SCALE, SpatialScale

CARDINAL = ((0, -1, "left"), (0, 1, "right"), (2, -1, "front"), (2, 1, "back"))


@dataclass
class TowerRoof:
    seed: np.ndarray
    candidate: np.ndarray
    surrounded: np.ndarray
    transition: np.ndarray
    wall: np.ndarray
    apex: np.ndarray
    slope: np.ndarray
    sections: list
    onset: int | None
    footprint: np.ndarray
    sides: dict
    limit: int


def points(mask):
    return np.argwhere(mask).tolist()


def section_profile(tower):
    sections = []
    levels = np.arange(tower.shape[1])[None, :, None]
    heightmap = np.where(tower, levels, -1).max(axis=1)
    for y in range(tower.shape[1]):
        binary = tower[:, y, :]
        xy = np.argwhere(binary)
        outline = np.argwhere(binary & ~ndimage.binary_erosion(binary))
        heights, counts = np.unique(heightmap[binary], return_counts=True)
        sections.append({"y": y, "area": len(xy), "contour_xz": outline.tolist(),
                         "bounds_xz": [xy.min(0).tolist(), xy.max(0).tolist()] if len(xy) else None,
                         "dimensions_xz": (np.ptp(xy, axis=0) + 1).tolist() if len(xy) else None,
                         "centroid_xz": xy.mean(0).tolist() if len(xy) else None,
                         "column_height_histogram": dict(zip(map(int, heights), map(int, counts), strict=True))})
    return sections


def estimate_onset(area, seed_levels, ratio, scale=NATIVE_SCALE):
    if len(seed_levels) < 4 or not np.any(area):
        return None
    top = int(np.flatnonzero(area)[-1])
    anchor = int(np.percentile(seed_levels, 55))
    d = scale.distance
    left = max(1, anchor - max(d(4), (top-anchor)//3))
    reference = np.median(area[left:anchor+d(2)])
    smooth = ndimage.median_filter(area, size=scale.kernel(3), mode="nearest")
    for y in range(left+d(2), top-d(3)):
        if (reference >= scale.area(8) and smooth[y-1] >= ratio*reference and smooth[y] < ratio*reference
                and y+d(4) < len(smooth) and np.count_nonzero(smooth[y:y+d(4)+1] < ratio*reference) >= d(4)
                and smooth[y+d(4)] < .72 * reference):
            return y
    return None


def side_taper(tower, onset, scale=NATIVE_SCALE):
    result = np.zeros(tower.shape, bool)
    upright = np.zeros(tower.shape, bool)
    sides = {}
    d = scale.distance
    for axis, sign, label in CARDINAL:
        volume = tower if axis == 0 else tower.transpose(2, 1, 0)
        length = volume.shape[0]
        scanned = volume if sign < 0 else volume[::-1]
        present = scanned.any(axis=0)
        depth = np.argmax(scanned, axis=0)
        rows = []
        for y in range(max(1, onset-d(4)), volume.shape[1]):
            marked = []
            for tangent in np.flatnonzero(present[y]):
                position = int(depth[y, tangent])
                lower = np.arange(max(0, y-d(5)), max(0, y-d(1)))
                upper = np.arange(y+d(2), min(volume.shape[1], y+d(5)+1))
                low = depth[lower, tangent][present[lower, tangent]]
                high = depth[upper, tangent][present[upper, tangent]]
                rotated = position if sign < 0 else length-1-position
                p = (rotated, y, int(tangent)) if axis == 0 else (int(tangent), y, rotated)
                if len(low) >= 2 and position >= np.median(low)+d(1):
                    result[p] = True
                    marked.append([int(tangent), position])
                elif len(low) >= 2 and len(high) >= 2 and np.ptp(np.r_[low, position, high]) <= d(1):
                    upright[p] = True
            if marked:
                rows.append({"height": y, "contracting_contour": marked})
        sides[label] = rows
    return result, upright, sides


def infer(data, old_domain, opts, *, protect_apex=True, steep=True):
    scale = SpatialScale(opts.get("pitch_ratio", 1.0))
    d = scale.distance
    geometry = BlockGeometry(data)
    seed = old_domain.seed["raised_roof"]
    wall_seed = old_domain.seed["raised_wall"]
    footprint = ndimage.binary_dilation((seed | wall_seed).any(axis=1), iterations=d(1))
    tower = old_domain.scope & footprint[:, None, :]
    area = tower.sum(axis=(0, 2))
    onset = estimate_onset(area, np.argwhere(seed)[:, 1], opts["onset_area_ratio"], scale) if steep else None
    sections = section_profile(tower)
    empty = np.zeros_like(tower)
    if onset is None:
        return TowerRoof(seed.copy(), old_domain.eligible["raised_roof"].copy(), empty.copy(), empty.copy(),
                         empty.copy(), empty.copy(), empty.copy(), sections, None, footprint, {}, opts["wave_steps"])
    slope, upright, sides = side_taper(tower, onset, scale)
    y = np.arange(tower.shape[1])[None, :, None]
    top = int(np.flatnonzero(area)[-1])
    protected = np.logical_or.reduce(list(old_domain.protected.values()))
    exposed = tower & geometry.surface
    upward = array_mask(tower.shape, map(tuple, data.coordinates[geometry.faces[:, 3]]))
    # A persistent pencil-thin cap is an uncertain finial candidate when the reference supplies apex evidence.
    cap = top
    while cap > onset and 0 < area[cap-1] <= scale.area(3):
        cap -= 1
    apex = exposed & (y >= cap) if protect_apex and top-cap >= d(2) and area[top] <= scale.area(3) else empty.copy()
    near_slope = ndimage.binary_dilation(slope, structure=SURFACE_NEIGHBORS, iterations=d(2))
    shoulder = np.any(tower[:, max(0, onset-d(4)):onset, :], axis=1)
    inset = ndimage.binary_erosion(shoulder, iterations=d(2))[:, None, :]
    supported = (slope & (y >= onset-d(1))) | (inset & (y >= onset+d(4))) | (upward & near_slope & (y >= onset))
    candidate = exposed & supported & ~protected & ~apex
    # Near the onset, a continuous vertical facade keeps its wall identity.
    wall = exposed & upright & ~slope & (y < onset+d(4)) & ~protected
    candidate &= ~wall
    anchor = seed & candidate
    bound = max(opts["wave_steps"], min(opts["max_roof_distance"], round((top-onset)*opts["seed_distance_fraction"])))
    connected = reachable(anchor, candidate, bound)
    transition = exposed & (y >= onset-d(2)) & (y <= onset+d(5)) & ~connected & ~wall & ~protected & ~apex
    return TowerRoof(anchor, candidate, connected, transition, wall, apex, slope, sections, onset, footprint, sides, bound)


def audit_old(domains, old, roof):
    seed = domains.seed["raised_roof"]
    historical = domains.eligible["raised_roof"]
    missing = historical & ~old["raised_roof"]
    bound = reachable(seed, historical, 9)
    unlimited = reachable(seed, historical, max(1, int(historical.sum())))
    candidate = roof.candidate
    return {"old_seed": int(seed.sum()), "old_completed": int(old["raised_roof"].sum()),
            "old_candidate": int(historical.sum()), "old_unassigned": int(missing.sum()),
            "old_missing_seed_disconnected": points(missing & ~unlimited),
            "old_missing_distance_only": points(missing & unlimited & ~bound),
            "old_missing_reachable": points(missing & bound),
            "revised_domain": int(candidate.sum()), "intersection": int((historical & candidate).sum()),
            "historical_only": points(historical & ~candidate), "revised_only": points(candidate & ~historical),
            "outside_old_domain_side_facing_evidence": points(candidate & ~historical & roof.slope),
            "revised_disconnected_or_out_of_bound": points(candidate & ~roof.surrounded),
            "revised_over_historical_wall": points(candidate & old["raised_wall"]),
            "possible_apex_detail": points(roof.apex), "geometric_wall": points(roof.wall),
            "uncertain_transition": points(roof.transition), "onset": roof.onset, "adaptive_seed_steps": roof.limit}

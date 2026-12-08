"""Localized surface and framed-opening hypotheses in the occupied voxel frame."""

from collections import Counter

import numpy as np
from scipy import ndimage

from src.agents.functional_tools import Patch
from src.agents.grounding.geometry_provider import cells
from src.geometry.block_observation import BlockGeometry
from src.geometry.spatial_scale import NATIVE_SCALE
from src.minecraft.functional_blocks import full_support


def opening_candidates(data, geometry, colors, inside, scale=NATIVE_SCALE, limit=12):
    """Find compact facade-plane recesses/glazing and supported two-cell entrances."""
    occupied = geometry.occupied
    found = {}
    facades = ((0, -1, "west", "left"), (0, 1, "east", "right"),
               (2, -1, "north", "front"), (2, 1, "south", "back"))
    palette = {tuple(p): data.palette[int(i)] for p, i in zip(data.coordinates, data.palette_indices, strict=True)}
    for axis, sign, facing, view in facades:
        face = occupied if axis == 0 else occupied.transpose(2, 1, 0)
        # Exterior-facing columns are indexed by local height and the other horizontal axis.
        first = np.argmax(face if sign < 0 else face[::-1], axis=0)
        depth = first if sign < 0 else face.shape[0] - 1 - first
        valid = face.any(axis=0)
        clues = np.zeros_like(valid)
        for y, t in np.argwhere(valid):
            p = (depth[y, t], y, t) if axis == 0 else (t, y, depth[y, t])
            state = palette[p].split("[")[0]
            rgb = colors.get(state, (150, 150, 150))
            clues[y, t] = state == "minecraft:glass" or float(np.mean(rgb)) < 100
        groups, count = ndimage.label(clues)
        for i in range(1, count + 1):
            points = np.argwhere(groups == i)
            if not scale.area(2) <= len(points) <= scale.area(20):
                continue
            y0, t0 = points.min(axis=0)
            y1, t1 = points.max(axis=0)
            if not (y0 > inside.floor_y + scale.distance(1) and y1 > y0
                    and t1-t0 <= scale.distance(4) and y1+1 < valid.shape[0]
                    and t0 > 0 and t1+1 < valid.shape[1]):
                continue
            region_depth = depth[tuple(points.T)]
            if np.ptp(region_depth) > scale.distance(1):
                continue
            frame = {(y, t) for y in range(y0-1, y1+2) for t in range(t0-1, t1+2)
                     if y in (y0-1, y1+1) or t in (t0-1, t1+1)}
            if sum(valid[y, t] and abs(int(depth[y, t])-int(np.median(region_depth))) <= scale.distance(1)
                   and not clues[y, t] for y, t in frame) < .8 * len(frame):
                continue
            xyz = {(int(d), int(y), int(t)) if axis == 0 else (int(t), int(y), int(d))
                   for (y, t), d in zip(points, region_depth, strict=True)}
            key = f"W{sum(p.kind == 'window' for p in found.values())+1:03d}"
            found[key] = Patch(xyz, "window", "window", facing=facing, geometry_metadata={
                "views": [view], "geometry_checks": "compact glazing/dark facade patch and bounded frame",
                "outline": [int(t1-t0+1), int(y1-y0+1)], "frame_support": True,
            })
        y = inside.floor_y + 1
        for t in range(1, valid.shape[1]-1):
            if y + 2 >= valid.shape[0]:
                break
            d = int(depth[y, t-1])
            frame = [(y, t-1), (y+1, t-1), (y, t+1), (y+1, t+1), (y+2, t)]
            if not all(valid[h, s] and depth[h, s] == d for h, s in frame):
                continue
            if not (0 <= d+sign < len(face) and 0 <= d-sign < len(face)):
                continue
            if any(face[d+k*sign, y:y+2, t].any() for k in (-1, 0, 1)):
                continue
            point = (d, y, t) if axis == 0 else (t, y, d)
            support = (point[0], y-1, point[2])
            interior = (d-sign, y, t) if axis == 0 else (t, y, d-sign)
            if not full_support(palette.get(support, "minecraft:air")) or not inside.core[interior]:
                continue
            key = f"D{sum(p.kind == 'door' for p in found.values())+1:03d}"
            found[key] = Patch({point, (point[0], y+1, point[2])}, "door", "door", facing=facing,
                               geometry_metadata={"views": [view], "compatible_types": ["door", "entrance"],
                                                  "geometry_checks": "framed, backed core, supported and clear",
                                                  "outline": [1, 2], "frame_support": True})
    return dict(list(found.items())[:limit])


def surface_candidates(data, colors, inside, *, scale=NATIVE_SCALE):
    geometry = BlockGeometry(data)
    found = opening_candidates(data, geometry, colors, inside, scale)
    protected_openings = set().union(*(region.cells for region in found.values()))
    xyz = data.coordinates
    levels = np.arange(data.dimensions[1])[None, :, None]
    top = np.where(geometry.occupied, levels, -1).max(axis=1)
    y_min, y_max = xyz[:, 1].min(), xyz[:, 1].max()
    height = y_max - y_min
    lifted = ndimage.median_filter(top, size=scale.kernel(3))
    roof_start = y_min + max(scale.distance(2), int(.22*height))
    palette = np.array([data.palette[int(index)].split("[")[0] for index in data.palette_indices])
    views = ("left", "right", "bottom", "top", "front", "back")
    primary_roof = (xyz[:, 1] == top[xyz[:, 0], xyz[:, 2]]) & (xyz[:, 1] >= roof_start)
    primary_roof &= abs(xyz[:, 1]-lifted[xyz[:, 0], xyz[:, 2]]) <= scale.distance(2)
    opaque = np.array([not name.endswith(("_door", "_pane", "_stairs", "_slab", "_fence", "_wall"))
                       for name in palette])
    valid = opaque & np.array([tuple(p) not in protected_openings for p in xyz])
    raised = xyz[:, 1] >= y_min + max(scale.distance(3), int(.55*height))
    base = xyz[:, 1] <= y_min + max(scale.distance(1), int(.05*height))
    side = geometry.faces[:, [0, 1, 4, 5]].any(axis=1)
    local_wall = ~primary_roof & ~base & side & (xyz[:, 1] < lifted[xyz[:, 0], xyz[:, 2]]-scale.distance(1))
    samples = [("foundation", base & side, ("foundation",), None),
               ("roof", primary_roof & ~raised, ("roof",), "lower roof surface"),
               ("roof", primary_roof & raised, ("roof", "spire", "dome"), "elevated roof surface")]
    for i in (0, 1, 4, 5):
        local = local_wall & geometry.faces[:, i]
        samples.extend((
            ("wall", local & ~raised & (palette != "minecraft:glass"), ("wall",), views[i]),
            ("wall", local & raised & (palette != "minecraft:glass"), ("wall", "tower"), views[i]),
        ))
    for label, selection, types, facing in samples:
        mask = np.zeros(data.dimensions, dtype=bool)
        mask[tuple(xyz[valid & selection].T)] = True
        group, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 2))
        sizes = np.bincount(group.ravel())
        for number in sorted(range(1, count+1), key=lambda i: -sizes[i])[:2]:
            if sizes[number] < scale.area(8):
                continue
            match = group[tuple(xyz.T)] == number
            region = cells(xyz[match])
            names = Counter(palette[match])
            rgb = [colors[n] for n in palette[match] if n in colors]
            normals = geometry.faces[match].mean(axis=0)
            supporting = [v for v, value in zip(views, normals, strict=True) if v != "bottom" and value >= .10]
            if not supporting:
                continue
            key = f"R{sum(p.kind in {'wall', 'roof', 'foundation'} for p in found.values())+1:03d}"
            found[key] = Patch(region, label, label, geometry_metadata={
                "views": [*supporting, "isometric"], "compatible_types": list(types), "orientation": facing,
                "exposed_face_fraction": dict(zip(views, np.round(normals, 3).tolist(), strict=True)),
                "mean_rgb": np.round(np.mean(rgb, axis=0), 1).tolist() if rgb else None,
                "source_palette": dict(names), "protected_occupied": sum(bool(inside.protected[p]) for p in region),
                "geometry_checks": "connected exposed surface with height and orientation support",
            })
    for key, label, mask in (("I001", "interior", inside.removal), ("I002", "floor", inside.floor_candidates)):
        if mask is not None and mask.any():
            found[key] = Patch(cells(np.argwhere(mask)), label, label, geometry_metadata={
                "views": ["front", "isometric"], "geometry_checks": "conservative analysis or supported clearance",
            })
    return found

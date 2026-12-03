"""Conservative interior masks and an offline collision/reachability proxy."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.geometry.block_observation import BlockGeometry
from src.minecraft.block_data import AIR, BlockData, split_block_state
from src.minecraft.functional_blocks import (
    DIRECTIONS,
    EMPTY,
    BlockMap,
    full_support,
    kind,
    opposite,
    shift,
    validate_door,
)
from src.minecraft.mock_world import Position


@dataclass
class InteriorMask:
    core: np.ndarray
    removal: np.ndarray
    protected: np.ndarray
    floor_y: int
    thickness: int
    closed_air: int
    status: str
    envelope: np.ndarray | None = None
    uncertain: np.ndarray | None = None
    floor_candidates: np.ndarray | None = None

    def report(self) -> dict:
        report = {"status": self.status, "estimated_interior_volume": int(self.core.sum()),
                "eligible_interior_blocks": int(self.removal.sum()), "protected_blocks": int(self.protected.sum()),
                "floor_y": self.floor_y, "shell_thickness": self.thickness, "closed_air": self.closed_air,
                "estimated_empty_space_ratio": (1 - int(self.removal.sum()) / int(self.core.sum()))
                if self.core.any() else None}
        if self.envelope is not None:
            report.update(analysis="multiscale_virtual_envelope", virtual_envelope_voxels=int(self.envelope.sum()),
                          uncertain_voxels=int(self.uncertain.sum()), supported_floor_candidates=int(self.floor_candidates.sum()))
        return report


def virtual_interior_mask(data: BlockData) -> InteriorMask:
    """Agree across narrow gap scales, and keep virtual closures outside the edit mask."""
    original = interior_mask(data)
    occupied = BlockGeometry(data).occupied
    padded = np.pad(occupied, 3)
    envelopes = []
    for gap in (1, 2):
        bridge = padded.copy()
        for axis in (0, 2):  # Vertical closing could invent a roof or floor.
            shape = [1, 1, 1]
            shape[axis] = gap + 1
            bridge |= ndimage.binary_closing(padded, structure=np.ones(shape, dtype=bool))
        envelopes.append(ndimage.binary_fill_holes(bridge)[3:-3, 3:-3, 3:-3])
    stable = envelopes[0] & envelopes[1]
    uncertain = envelopes[0] ^ envelopes[1]
    interior_air = stable & ~occupied
    # Require a sizable cavity supported by both narrow-gap assumptions, or an original closed core.
    trusted = stable if interior_air.sum() >= max(8, .015 * occupied.sum()) else original.core
    dist = ndimage.distance_transform_edt(np.pad(trusted, 1))[1:-1, 1:-1, 1:-1]
    y = np.arange(data.dimensions[1])[None, :, None]
    core = (dist > original.thickness) & (y > original.floor_y) & ~ndimage.binary_dilation(uncertain)
    paired = core[:, :-1, :] & core[:, 1:, :]
    core[:, :-1, :] &= paired | np.pad(paired[:, :-1, :], ((0, 0), (1, 0), (0, 0)))
    core[:, -1, :] &= paired[:, -1, :]
    protected = occupied & ~core
    stages = ("_door", "_pane", "_stairs", "_slab", "_wall", "_fence")
    for p, index in zip(data.coordinates, data.palette_indices, strict=True):
        block = kind(data.palette[int(index)])
        if block.endswith(stages) or block == "minecraft:glass":
            protected[tuple(p)] = True
            if p[1] > 0:
                protected[p[0], p[1]-1, p[2]] |= occupied[p[0], p[1]-1, p[2]]
    removal = occupied & core & ~protected
    floors = np.zeros_like(occupied)
    # Leave floor creation disabled until a localized entrance fixes the walking height.
    status = "eligible" if removal.any() else "already_clear" if core.any() else "uncertain_enclosure"
    return InteriorMask(core, removal, protected, original.floor_y, original.thickness, int(interior_air.sum()),
                        status, envelopes[1], uncertain, floors)


def interior_mask(data: BlockData, floor_y: int | None = None) -> InteriorMask:
    geometry = BlockGeometry(data)
    shape = data.dimensions
    height = np.arange(shape[1])[None, :, None]
    bottom = np.where(geometry.occupied, height, shape[1]).min(axis=1)
    if floor_y is None:
        floor_y = Counter(bottom[bottom < shape[1]].tolist()).most_common(1)[0][0]
    if not 0 <= floor_y < shape[1] - 1:
        raise ValueError("Floor level is outside the building grid.")
    span = np.ptp(data.coordinates, axis=0) + 1
    thickness = max(1, min(4, round(float(min(span)) * .06)))
    distance = ndimage.distance_transform_edt(np.pad(geometry.envelope, 1))[1:-1, 1:-1, 1:-1]
    core = geometry.envelope & (distance > thickness) & (height > floor_y)
    # Wall cavities and single-height cracks cannot justify removal or a new floor.
    pairs = core[:, :-1, :] & core[:, 1:, :]
    core = np.zeros_like(core)
    core[:, :-1, :] |= pairs
    core[:, 1:, :] |= pairs
    protected = geometry.occupied & (~core | geometry.surface)
    for coords, index in zip(data.coordinates, data.palette_indices, strict=True):
        block = kind(data.palette[int(index)])
        if block.endswith(("_door", "_pane", "_stairs", "_fence", "_wall", "_slab")) or block == "minecraft:glass":
            protected[tuple(coords)] = True
    removal = core & geometry.occupied & ~protected
    status = ("uncertain_enclosure" if not core.any() else "eligible" if removal.any() else "already_clear")
    return InteriorMask(core, removal, protected, floor_y, thickness, int(geometry.interior_air.sum()), status)


def _solid_intervals(state: str) -> tuple[tuple[float, float], ...]:
    block, props = split_block_state(state)
    if block in AIR:
        return ()
    if block.endswith("_slab"):
        return {"bottom": ((0, .5),), "top": ((.5, 1),)}.get(props.get("type"), ((0, 1),))
    if block.endswith(("_fence", "_wall")):
        return ((0, 1.5),)
    if block.endswith("_door") and props.get("open") == "true":
        return ()
    # Panes cross the centerline. Corner stairs use a conservative full-cell proxy.
    return ((0, 1),)


def navigation(blocks: BlockMap, dimensions: Position, start: Position, end: Position,
               *, open_wooden_doors: bool = False, limit: int = 40_000) -> dict:
    """BFS through centered player columns with half-block floor heights."""
    world = blocks.copy()
    opened = []
    if open_wooden_doors:
        for p, state in blocks.items():
            block, props = split_block_state(state)
            if (block.endswith("_door") and block != "minecraft:iron_door" and props.get("half") == "lower"
                    and not validate_door(blocks, p)):
                for cell in (p, shift(p, (0, 1, 0))):
                    name, state_props = split_block_state(world[cell])
                    state_props["open"] = "true"
                    world[cell] = name + "[" + ",".join(f"{k}={v}" for k, v in state_props.items()) + "]"
                opened.append(p)

    def walkable(p: Position) -> float | None:
        x, y, z = p
        if not (0 <= x < dimensions[0] and 1 <= y < dimensions[1] - 1 and 0 <= z < dimensions[2]):
            return None
        below = world.get((x, y - 1, z), EMPTY)
        block, props = split_block_state(below)
        stair_support = block.endswith("_stairs") and props.get("shape") == "straight"
        if not full_support(below) and not stair_support and not block.endswith("_slab"):
            return None
        floor = y - .5 if props.get("type") == "bottom" else float(y)
        for level in (y - 1, y, y + 1):
            state = world.get((x, level, z), EMPTY)
            if any(level + hi > floor and level + lo < floor + 1.8 for lo, hi in _solid_intervals(state)):
                return None
        return floor

    initial, goal = walkable(start), walkable(end)
    parents = {start: None} if initial is not None else {}
    queue = deque([(start, initial)]) if initial is not None and goal is not None else deque()
    reached = False
    obstacles = {p for p, clear in ((start, initial), (end, goal)) if clear is None}
    while queue and len(parents) < limit:
        p, floor = queue.popleft()
        reached |= p == end
        for facing, (dx, _, dz) in DIRECTIONS.items():
            for dy in (-1, 0, 1):
                q = shift(p, (dx, dy, dz))
                if q in parents:
                    continue
                other = walkable(q)
                if other is None:
                    for cell in (q, shift(q, (0, 1, 0))):
                        if len(obstacles) < 24 and cell in world and _solid_intervals(world[cell]):
                            obstacles.add(cell)
                    continue
                rise = other - floor
                if abs(rise) > .5:
                    upper_cell = q if rise > 0 else p
                    lower_cell = p if rise > 0 else q
                    stair, options = split_block_state(world.get(shift(upper_cell, (0, -1, 0)), EMPTY))
                    if (abs(rise) != 1 or not stair.endswith("_stairs") or options.get("half") != "bottom"
                            or options.get("shape") != "straight"
                            or options.get("facing") != (facing if rise > 0 else opposite(facing))
                            or world.get(shift(lower_cell, (0, 2, 0)), EMPTY) not in AIR):
                        continue
                # An open door is a thin plate. Cross along its doorway axis.
                if any(kind(s).endswith("_door") and (f := split_block_state(s)[1].get("facing")) in DIRECTIONS
                       and (abs(dx), abs(dz)) != (abs(DIRECTIONS[f][0]), abs(DIRECTIONS[f][2]))
                       for s in (world.get(p, EMPTY), world.get(q, EMPTY))):
                    continue
                parents[q] = p
                queue.append((q, other))
    path = []
    if reached:
        node = end
        while node is not None:
            path.append(node)
            node = parents[node]
        path.reverse()
    return {"reachable": True if reached else None if queue else False,
            "visited": len(parents), "visited_cells": sorted(parents),
            "path": path, "path_length": len(path) - 1 if reached else None, "opened_wooden_doors": opened,
            "blocking_obstacles": sorted(obstacles),
            "search_limit": limit, "search_limit_reached": bool(queue),
            "model": "centerline player proxy; slabs partial; straight stair support; corner stairs and pane centers block",
            "minecraft_in_game": "not_tested"}

"""Typed observation and bounded editing tools backed by Mock World."""

import json
import re
from collections import Counter, deque
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.geometry.block_observation import AXES, BlockGeometry, bounding_box
from src.geometry.editing_preview import VIEWS, render_view
from src.minecraft.block_data import AIR, BlockData, split_block_state
from src.minecraft.mock_world import Position

View = Literal["front", "back", "left", "right", "top", "isometric"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Bounds(Schema):
    min: Position
    max: Position


class Region(Schema):
    region_id: str
    candidate_kind: str
    semantic_label: str
    bounding_box: Bounds
    mask_reference: str
    current_materials: list[str]
    proposed_materials: list[str]
    confidence: float = Field(ge=0, le=1)
    evidence: list[str]
    preserve_geometry: bool
    editable: bool
    observation_status: Literal["observed", "inferred", "unknown"]


class Empty(Schema):
    pass


class RegionArg(Schema):
    region_id: str


class RegionMaterial(RegionArg):
    block_id: str


class BoxArg(Schema):
    bounding_box: Bounds


class BoxMaterial(BoxArg):
    block_id: str


class Replace(BoxArg):
    source_block: str
    target_block: str


class Place(Schema):
    position: Position
    block_id: str


class Section(Schema):
    axis: Literal["x", "y", "z"]
    index: int


class Level(Schema):
    level: int


class Preview(Schema):
    view_name: View


class PathQuery(Schema):
    start: Position
    end: Position


class RegionShape(RegionArg):
    parameters: BoxArg


class Furnish(Schema):
    parameters: Place


class Interior(Schema):
    parameters: BoxMaterial


class ToolResult(Schema):
    ok: bool
    data: dict


TOOLS = {
    "get_building_summary": Empty, "list_regions": Empty, "inspect_region": RegionArg,
    "inspect_blocks": BoxArg, "get_region_materials": RegionArg, "get_preview": Preview,
    "get_cross_section": Section, "get_floorplan": Level, "get_available_block_palette": Empty,
    "replace_region_material": RegionMaterial, "replace_blocks": Replace, "set_block": Place,
    "fill_region": BoxMaterial, "carve_region": BoxArg, "create_window": RegionShape,
    "create_entrance": RegionShape, "refine_roof": RegionMaterial, "create_room": Interior,
    "create_stairs": Interior, "place_furniture": Furnish, "validate_geometry_preservation": Empty,
    "validate_block_states": Empty, "validate_openings": Empty, "validate_reachability": PathQuery,
    "get_edit_diff": Empty, "rollback_last_edit": Empty,
}


def tool_schemas() -> list[dict]:
    return [{"name": name, "arguments": model.model_json_schema(),
             "result": ToolResult.model_json_schema()} for name, model in TOOLS.items()]


def make_candidates(geometry: BlockGeometry, *, refine: bool = False) -> tuple[list[Region], dict[str, np.ndarray]]:
    regions, masks = [], {}
    for index, (kind, coords, evidence) in enumerate(geometry.candidates(refine=refine), 1):
        identifier = f"R{index:03d}"
        masks[identifier] = coords
        opening = kind.startswith("opening_")
        bounds = bounding_box(coords)
        regions.append(Region(
            region_id=identifier, candidate_kind=kind, semantic_label="unknown",
            bounding_box=Bounds(min=tuple(bounds["min"]), max=tuple(bounds["max"])),
            mask_reference=f"region_masks.npz#{identifier}", current_materials=[], proposed_materials=[],
            confidence=0.0, evidence=[evidence], preserve_geometry=True, editable=not opening,
            observation_status="unknown",
        ))
    return regions, masks


class EditingTools:
    def __init__(self, source: BlockData, regions: list[Region], masks: dict[str, np.ndarray],
                 palette: dict, config: dict, output: Path, *, geometry_origin: dict | None = None):
        self.source = source
        self.world = source.to_mock_world()
        self.offset = np.array(source.offset)
        self.initial = self.world.blocks.copy()
        self.geometry = BlockGeometry(source)
        self.geometry_origin = geometry_origin
        self.regions = {region.region_id: region for region in regions}
        self.masks = {name: {tuple(map(int, row)) for row in coords} for name, coords in masks.items()}
        self.palette = palette
        self.config = config
        self.output = output
        self.actions = []
        self.history = []
        self.trace = []
        self.limit = config["max_tool_calls"]
        self.geometry_allowed = {position for name in config["editable_geometry_regions"]
                                 for position in self.masks.get(name, ())}
        self.geometry_allowed.update(tuple(map(int, p)) for p in np.argwhere(self.geometry.interior_air)
                                     if config["features"]["interior_generation"])
        self.exterior = {tuple(map(int, p)) for p in np.argwhere(self.geometry.surface)}
        self.protected = self.exterior - self.geometry_allowed
        self.openings = []

    def call(self, name: str, arguments: dict) -> ToolResult:
        if len(self.trace) >= self.limit:
            raise RuntimeError("Tool call limit reached.")
        try:
            argument = TOOLS[name].model_validate_json(json.dumps(arguments))
            result = ToolResult(ok=True, data=getattr(self, name)(**dict(argument)))
        except (KeyError, ValueError) as error:
            result = ToolResult(ok=False, data={"error": str(error)})
        self.trace.append({"tool": name, "ok": result.ok})
        return result

    def blocks(self) -> BlockData:
        return BlockData.from_mock_world(self.world, self.source.dimensions, self.source.offset)

    def world_position(self, position: Position) -> Position:
        return tuple(int(value + shift) for value, shift in zip(position, self.offset, strict=True))

    def check_position(self, position: Position) -> None:
        if any(not 0 <= value < size for value, size in zip(position, self.source.dimensions, strict=True)):
            raise ValueError(f"Position outside local bounds: {position}")

    def box(self, bounds: Bounds, *, cap: int | None = None) -> list[Position]:
        self.check_position(bounds.min)
        self.check_position(bounds.max)
        shape = [high - low + 1 for low, high in zip(bounds.min, bounds.max, strict=True)]
        if min(shape) < 1 or (cap is not None and int(np.prod(shape)) > cap):
            raise ValueError("Bounding box is inverted or exceeds the operation limit.")
        return [tuple(int(v + lo) for v, lo in zip(index, bounds.min, strict=True)) for index in np.ndindex(*shape)]

    def state(self, position: Position) -> str:
        return self.world.get_block(self.world_position(position))

    def valid_state(self, state: str) -> bool:
        if not re.fullmatch(r"minecraft:[a-z0-9_]+(?:\[[a-z_]+=[a-z0-9_]+(?:,[a-z_]+=[a-z0-9_]+)*\])?", state):
            return False
        block, attributes = split_block_state(state)
        if block == "minecraft:air":
            return not attributes
        if block not in self.palette or len(attributes) != state.count("="):
            return False
        options = self.palette[block].get("states", {})
        return all(key in options and value in options[key] for key, value in attributes.items())

    def apply(self, operation: str, changes: dict[Position, str], *, opening: bool = False) -> dict:
        pending = []
        for position, new in sorted(changes.items()):
            self.check_position(position)
            if not self.valid_state(new):
                raise ValueError(f"Block is outside the allowed palette or has invalid states: {new}")
            previous = self.state(position)
            if previous == new:
                continue
            changes_geometry = (previous in AIR) != (new in AIR)
            if changes_geometry and (self.config["features"]["geometry_preservation_constraint"]
                                     or position in self.protected or position not in self.geometry_allowed):
                raise ValueError(f"Geometry change is blocked at {position}.")
            pending.append((position, previous, new))
        if len(pending) > self.config["max_changes_per_action"]:
            raise ValueError("Edit exceeds the per-action block limit.")
        if self.config["max_total_changes"] < sum(len(row[0]) for row in self.history) + len(pending):
            raise ValueError("Edit exceeds the total block limit.")
        if not pending:
            return {"changed": 0}
        for position, _, new in pending:
            self._write(position, new)
        action = {"operation": operation, "status": "applied", "changes": pending}
        self.actions.append(action)
        self.history.append((pending, opening, action))
        if opening:
            self.openings.append([p for p, _, _ in pending])
        return {"changed": len(pending)}

    def _write(self, position: Position, state: str) -> None:
        world_position = self.world_position(position)
        if state in AIR:
            self.world.blocks.pop(world_position, None)
        else:
            self.world.set_block(world_position, state)

    def get_building_summary(self) -> dict:
        result = BlockGeometry(self.blocks()).summary()
        if self.geometry_origin:
            result["geometry_origin"] = self.geometry_origin
        return result

    def list_regions(self) -> dict:
        return {"regions": [region.model_dump(mode="json") for region in self.regions.values()]}

    def inspect_region(self, region_id: str) -> dict:
        return {**self.regions[region_id].model_dump(mode="json"), "size": len(self.masks[region_id]),
                "material_counts": self.get_region_materials(region_id)["materials"]}

    def inspect_blocks(self, bounding_box: Bounds) -> dict:
        points = self.box(bounding_box, cap=4096)
        states = [self.state(point) for point in points]
        return {"volume": len(points), "sample": list(zip(points[:32], states[:32], strict=True)),
                "materials": dict(Counter(states))}

    def get_region_materials(self, region_id: str) -> dict:
        return {"materials": dict(Counter(self.state(p) for p in self.masks[region_id]))}

    def get_preview(self, view_name: View) -> dict:
        if view_name not in VIEWS:
            raise ValueError("Unknown view.")
        name = f"tool_{view_name}.png"
        projection = render_view(self.blocks(), view_name, self.output / name, self.colors())
        return {"image": name, "projection": projection}

    def colors(self) -> dict:
        return {block: entry["rgb"] for block, entry in self.palette.items()}

    def get_cross_section(self, axis: str, index: int) -> dict:
        geometry = BlockGeometry(self.blocks())
        coords = np.argwhere(geometry.section(axis, index))
        return {"axis": axis, "index": index, "occupied_count": len(coords), "remaining_axes":
                [key for key in AXES if key != axis], "occupied_sample": coords[:32].tolist()}

    def get_floorplan(self, level: int) -> dict:
        return self.get_cross_section("y", level)

    def get_available_block_palette(self) -> dict:
        return {"palette": self.palette}

    def replace_region_material(self, region_id: str, block_id: str) -> dict:
        return self._paint_mask(region_id, block_id, "replace_region_material")

    def _paint_mask(self, region_id: str, block_id: str, operation: str) -> dict:
        if not self.regions[region_id].editable or block_id in AIR:
            raise ValueError("Region or target state is unavailable for material editing.")
        return self.apply(operation, {p: block_id for p in self.masks[region_id] if self.state(p) not in AIR})

    def replace_blocks(self, bounding_box: Bounds, source_block: str, target_block: str) -> dict:
        if not self.valid_state(source_block):
            raise ValueError("Invalid source state.")
        return self.apply("replace_blocks", {p: target_block for p in self.box(bounding_box, cap=8192)
                                            if self.state(p) == source_block})

    def set_block(self, position: Position, block_id: str) -> dict:
        return self.apply("set_block", {position: block_id})

    def fill_region(self, bounding_box: Bounds, block_id: str) -> dict:
        return self.apply("fill_region", dict.fromkeys(self.box(bounding_box, cap=8192), block_id))

    def carve_region(self, bounding_box: Bounds) -> dict:
        return self.apply("carve_region", dict.fromkeys(self.box(bounding_box, cap=8192), "minecraft:air"))

    def _opening(self, name: str, region_id: str, parameters: BoxArg, state: str) -> dict:
        points = self.box(parameters.bounding_box, cap=64)
        if region_id not in self.config["editable_geometry_regions"] or not set(points) <= self.masks[region_id]:
            raise ValueError("Opening must fit an explicitly enabled region mask.")
        return self.apply(name, dict.fromkeys(points, state), opening=state in AIR)

    def create_window(self, region_id: str, parameters: BoxArg) -> dict:
        return self._opening("create_window", region_id, parameters, "minecraft:glass")

    def create_entrance(self, region_id: str, parameters: BoxArg) -> dict:
        return self._opening("create_entrance", region_id, parameters, "minecraft:air")

    def refine_roof(self, region_id: str, block_id: str) -> dict:
        if self.regions[region_id].candidate_kind not in ("upper_surface", "upward_surface"):
            raise ValueError("Roof refinement needs an upward-surface mask.")
        return self._paint_mask(region_id, block_id, "refine_roof")

    def _generated(self, changes: dict, operation: str) -> dict:
        if not self.config["features"]["interior_generation"]:
            raise ValueError("Interior generation is disabled.")
        for position in changes:
            self.check_position(position)
            if not self.geometry.interior_air[position]:
                raise ValueError("Generated interior edits must stay in closed interior air.")
        return {**self.apply(operation, changes), "observation_status": "generated"}

    def create_room(self, parameters: BoxMaterial) -> dict:
        bounds = parameters.bounding_box
        points = self.box(bounds, cap=4096)
        shell = {p: parameters.block_id for p in points if
                 any(p[i] in (bounds.min[i], bounds.max[i]) for i in range(3))}
        return self._generated(shell, "create_room")

    def create_stairs(self, parameters: BoxMaterial) -> dict:
        low, high = parameters.bounding_box.min, parameters.bounding_box.max
        if high[0] - low[0] != high[1] - low[1] or high[2] != low[2]:
            raise ValueError("Stair steps need equal X and Y spans and one Z column.")
        self.box(parameters.bounding_box, cap=4096)
        return self._generated({(x, low[1] + x - low[0], low[2]): parameters.block_id
                                for x in range(low[0], high[0] + 1)}, "create_stairs")

    def place_furniture(self, parameters: Place) -> dict:
        return self._generated({parameters.position: parameters.block_id}, "place_furniture")

    def get_edit_diff(self) -> dict:
        current = self.world.blocks
        before, after = self.initial.keys(), current.keys()
        before_bounds = bounding_box(np.asarray(list(before))) if before else None
        after_bounds = bounding_box(np.asarray(list(after))) if after else None
        return {"added": len(after - before), "removed": len(before - after),
                "material_changed": sum(current[p] != self.initial[p] for p in before & after),
                "bounds_unchanged": before_bounds == after_bounds}

    def validate_geometry_preservation(self) -> dict:
        changed = self.initial.keys() ^ self.world.blocks.keys()
        violations = sum(self.world_position(p) in changed for p in self.protected)
        exterior_removed = sum(self.world_position(p) in changed for p in self.exterior)
        return {**self.get_edit_diff(), "protected_violations": violations,
                "exterior_preservation": 1 - exterior_removed / max(1, len(self.exterior)),
                "valid": violations == 0 and (not changed or not self.config["features"]["geometry_preservation_constraint"])}

    def validate_block_states(self) -> dict:
        invalid = Counter(state for state in self.world.blocks.values() if not self.valid_state(state))
        return {"valid": not invalid, "invalid": dict(invalid)}

    def validate_openings(self) -> dict:
        checked = []
        for points in self.openings:
            opening = set(points)
            pairs = [(x, y, z) for x, y, z in opening if (x, y + 1, z) in opening]
            clear = any(self.state(p) in AIR and self.state((p[0], p[1] + 1, p[2])) in AIR for p in pairs)
            checked.append(clear)
        return {"valid": all(checked), "checked": len(checked), "clear_two_blocks_high": checked}

    def validate_reachability(self, start: Position, end: Position) -> dict:
        def walkable(p):
            x, y, z = p
            w, h, d = self.source.dimensions
            return (0 <= x < w and 1 <= y < h - 1 and 0 <= z < d and self.state(p) in AIR
                    and self.state((x, y + 1, z)) in AIR and self.state((x, y - 1, z)) not in AIR)

        if not walkable(start) or not walkable(end):
            return {"reachable": False, "visited": 0, "reason": "endpoint lacks floor or headroom"}
        queue, seen = deque([start]), {start}
        while queue:
            x, y, z = queue.popleft()
            if (x, y, z) == end:
                return {"reachable": True, "visited": len(seen), "reason": "walkable cells connected"}
            for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                for dy in (0, 1, -1):
                    nxt = (x + dx, y + dy, z + dz)
                    if nxt not in seen and walkable(nxt):
                        if dy and (self.state((x, y + 2, z)) not in AIR if dy > 0
                                   else self.state((nxt[0], y + 1, nxt[2])) not in AIR):
                            continue
                        seen.add(nxt)
                        queue.append(nxt)
        return {"reachable": False, "visited": len(seen), "reason": "no path in block occupancy model"}

    def rollback_last_edit(self) -> dict:
        if not self.history:
            return {"rolled_back": 0}
        pending, opening, action = self.history.pop()
        for position, previous, _ in reversed(pending):
            self._write(position, previous)
        if opening:
            self.openings.pop()
        action["status"] = "rolled_back"
        return {"rolled_back": len(pending)}

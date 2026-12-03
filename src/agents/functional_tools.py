"""Bounded semantic editing tools, with atomic commits and audited rollback."""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.geometry.block_observation import BlockGeometry
from src.minecraft.block_data import BlockData
from src.minecraft.functional_blocks import (
    DIRECTIONS,
    EMPTY,
    BlockMap,
    clockwise,
    connected_state,
    door_pair,
    full_support,
    functional_report,
    kind,
    resolve,
    shift,
    validate_door,
)
from src.minecraft.interior import interior_mask, navigation, virtual_interior_mask
from src.minecraft.mock_world import MockWorld, Position


class EditPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_total_changes: int = Field(gt=0)
    max_added: int = Field(ge=0)
    max_removed: int = Field(ge=0)
    max_material_changes: int = Field(ge=0)
    max_interior_removed: int = Field(ge=0)
    max_region_edits: int = Field(gt=0)
    max_structural_ratio: float = Field(ge=0, le=1)
    min_exterior_preservation: float = Field(ge=0, le=1)
    min_confidence: float = Field(ge=0, le=1)
    max_tool_calls: int = Field(gt=0)
    max_feedback_iterations: int = Field(ge=0, le=2)
    max_requests: int = Field(ge=2)
    max_input_tokens: int = Field(gt=0, le=272_000)
    max_output_tokens: int = Field(ge=16)
    material_confidence: float | None = Field(default=None, ge=0, le=1)
    localized_confidence: float = Field(default=.70, ge=0, le=1)
    structural_confidence: float = Field(default=.80, ge=0, le=1)
    max_material_patch: int = Field(default=360, gt=0)
    material_evidence: dict[str, list[str]] = Field(default_factory=dict)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tool: str
    region_id: str | None = None
    position: list[int] | None = Field(default=None, min_length=3, max_length=3)
    target: list[int] | None = Field(default=None, min_length=3, max_length=3)
    block_id: str | None = None
    facing: Literal["north", "east", "south", "west"] | None = None
    half: Literal["top", "bottom", "double"] | None = None
    view: Literal["front", "back", "left", "right", "top", "isometric"] | None = None
    axis: Literal["x", "y", "z"] | None = None
    layer: int | None = None
    width: Literal[1, 2] = 1


@dataclass
class Patch:
    cells: set[Position]
    kind: str
    label: str = "unknown"
    confidence: float = 0
    evidence: tuple[str, ...] = ()
    facing: str | None = None
    registered_mask: dict | None = None
    geometry_metadata: dict | None = None
    component: dict | None = None


class ToolRejection(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class FunctionalEditor:
    def __init__(self, data: BlockData, regions: dict[str, Patch], policy: EditPolicy, materials: dict, tools: dict):
        self.data, self.regions, self.policy = data, regions, policy
        self.materials, self.tools = materials, tools
        dx, dy, dz = data.offset
        self.blocks = {(x-dx, y-dy, z-dz): state for (x, y, z), state in data.to_mock_world().blocks.items()}
        self.initial = self.blocks.copy()
        self.geometry = BlockGeometry(data)
        self.shell = {tuple(map(int, row)) for row in np.argwhere(self.geometry.surface)}
        self.v2 = policy.material_confidence is not None
        self.inside = virtual_interior_mask(data) if self.v2 else interior_mask(data)
        self.history: list[tuple[BlockMap, dict]] = []
        self.actions: list[dict] = []
        self.trace: list[dict] = []
        self.rollbacks: list[dict] = []
        self.region_edits: Counter = Counter()
        self.removals: set[Position] = set()

    def snapshot(self) -> BlockData:
        world = MockWorld()
        world.blocks = {shift(p, self.data.offset): state for p, state in sorted(self.blocks.items())}
        return BlockData.from_mock_world(world, self.data.dimensions, self.data.offset)

    def diff(self) -> dict:
        added, removed = self.blocks.keys() - self.initial.keys(), self.initial.keys() - self.blocks.keys()
        material = sorted(p for p in self.blocks.keys() & self.initial.keys() if self.blocks[p] != self.initial[p])
        return {"added": sorted(added), "removed": sorted(removed), "material_changes": material,
                "exterior_preservation": 1 - len(removed & self.shell) / max(1, len(self.shell)),
                "silhouette_iou_proxy": self._silhouette(self.blocks),
                "protected_exterior_removed": len(removed & self.shell)}

    def _silhouette(self, blocks: BlockMap) -> dict:
        volume = np.zeros(self.data.dimensions, dtype=bool)
        if blocks:
            volume[tuple(np.asarray(list(blocks)).T)] = True
        result = {}
        for axis, name in enumerate("xyz"):
            before, after = self.geometry.occupied.any(axis=axis), volume.any(axis=axis)
            result[name] = float((before & after).sum() / max(1, (before | after).sum()))
        return result

    def _patch(self, command: Command) -> Patch:
        if command.region_id not in self.regions:
            raise ToolRejection("unknown_region_id", "Unknown region ID.")
        return self.regions[command.region_id]

    def _material(self, command: Command, label: str) -> str:
        if command.block_id not in self.materials.get(label, []):
            raise ValueError(f"Block ID is outside the allowlist for {label}.")
        return command.block_id

    def _door(self, command: Command, p: Position) -> BlockMap:
        block = self._material(command, "door")
        if block == "minecraft:iron_door":
            raise ValueError("An iron door requires an independently validated actuator.")
        if command.facing not in DIRECTIONS:
            raise ValueError("Door requires a cardinal approach direction.")
        if command.width == 1:
            return door_pair(self.blocks, p, block, command.facing)
        q = shift(p, DIRECTIONS[clockwise(command.facing)])
        return {**door_pair(self.blocks, p, block, command.facing, "left"),
                **door_pair(self.blocks, q, block, command.facing, "right")}

    def _propose(self, command: Command, patch: Patch) -> BlockMap:
        name, cells = command.tool, patch.cells
        p = tuple(command.position) if command.position is not None else None
        if name == "replace_region_material":
            block = self._material(command, patch.label)
            if block.endswith(("_stairs", "_door", "_pane", "_slab", "_fence", "_wall")):
                raise ValueError("Functional shapes must use a placement tool.")
            return {q: resolve(block) for q in cells & self.blocks.keys()
                    if not kind(self.blocks[q]).endswith(("_door", "_pane", "_stairs", "_slab", "_fence", "_wall"))}
        if name in {"repair_surface", "fill_region"} and patch.kind == "small_gap":
            block = self._material(command, patch.label)
            if block.endswith(("_stairs", "_door", "_pane", "_slab", "_fence", "_wall")):
                raise ValueError("Surface repair requires a full block.")
            neighbors = (*DIRECTIONS.values(), (0, 1, 0), (0, -1, 0))
            return {q: resolve(block) for q in cells - self.blocks.keys()
                    if sum(full_support(self.blocks.get(shift(q, delta), EMPTY)) for delta in neighbors) >= 5}
        if name == "remove_isolated_blocks" and patch.kind == "isolated":
            neighbors = (*DIRECTIONS.values(), (0, 1, 0), (0, -1, 0))
            return {q: EMPTY for q in cells & self.blocks.keys()
                    if not any(shift(q, delta) in self.blocks for delta in neighbors)}
        if name in {"hollow_interior", "carve_region"} and patch.kind == "interior":
            return {q: EMPTY for q in cells & self.blocks.keys() if self.inside.removal[q]}
        if name == "ensure_walkable_floor" and patch.kind == "floor":
            block = self._material(command, "floor")
            return {q: resolve(block) for q in cells - self.blocks.keys()
                    if full_support(self.blocks.get(shift(q, (0, -1, 0)), EMPTY))
                    and all(shift(q, (0, k, 0)) not in self.blocks for k in (1, 2))}
        if name == "place_door" and patch.kind == "door" and p in cells:
            if patch.facing and command.facing != patch.facing:
                raise ValueError("Door facing conflicts with the grounded exterior approach.")
            return self._door(command, p)
        if name == "remove_door" and patch.kind == "door" and p in cells:
            issues = validate_door(self.blocks, p)
            if issues:
                raise ValueError(issues[0])
            low = shift(p, (0, -1, 0)) if "half=upper" in self.blocks[p] else p
            return {low: EMPTY, shift(low, (0, 1, 0)): EMPTY}
        if name in {"place_window", "replace_window_with_panes"} and patch.kind == "window":
            return {q: resolve(self._material(command, "window")) for q in cells}
        if name in {"place_stairs", "refine_staircase", "refine_sloped_roof"} and patch.kind in {"stairs", "roof"}:
            if command.facing not in DIRECTIONS:
                raise ValueError("Stairs require a cardinal facing.")
            block = self._material(command, patch.kind)
            if not block.endswith("_stairs"):
                raise ValueError("A stair block is required.")
            targets = cells if p is None else cells & {p}
            if name in {"refine_staircase", "refine_sloped_roof"}:
                dx, _, dz = DIRECTIONS[command.facing]
                targets = {q for q in targets if shift(q, (0, 1, 0)) not in self.blocks
                           and shift(q, (dx, 1, dz)) in self.blocks}
            return {q: resolve(block, facing=command.facing, half=command.half or "bottom") for q in targets & self.blocks.keys()}
        if name in {"place_slab", "place_railing"} and patch.kind == {"place_slab": "slab", "place_railing": "railing"}[name]:
            block = self._material(command, patch.kind)
            values = {"type": command.half or "bottom"} if patch.kind == "slab" else {}
            return {q: resolve(block, **values) for q in (cells if p is None else cells & {p})}
        raise ValueError("Tool requires a compatible, grounded region.")

    def _transaction(self, command: Command) -> dict:
        patch = self._patch(command)
        material_only = command.tool == "replace_region_material"
        if self.v2:
            self._check_evidence(command, patch, material_only)
        elif patch.confidence < self.policy.min_confidence or not patch.evidence:
            raise ToolRejection("insufficient_confidence", "Region grounding does not meet the configured confidence and evidence requirement.")
        if self.region_edits[command.region_id] >= self.policy.max_region_edits:
            raise ValueError("Region edit limit reached.")
        proposed = self._propose(command, patch)
        if not proposed.keys() <= patch.cells:
            raise ValueError("Edit extends beyond its grounded mask.")
        if any(not all(0 <= a < b for a, b in zip(p, self.data.dimensions, strict=True)) for p in proposed):
            raise ValueError("Coordinates are outside the experiment volume.")
        candidate = self.blocks.copy()
        for p, state in proposed.items():
            if state == EMPTY:
                candidate.pop(p, None)
            else:
                candidate[p] = state
        neighbors = (*DIRECTIONS.values(), (0, 1, 0), (0, -1, 0))
        dirty = set(proposed) | {shift(p, delta) for p in proposed for delta in neighbors}
        for p in sorted(dirty & candidate.keys()) if not (self.v2 and material_only) else ():
            if kind(candidate[p]).endswith(("_pane", "_stairs", "_fence", "_wall")):
                candidate[p] = connected_state(candidate, p)
        changed = {p for p in self.blocks.keys() | candidate.keys() if self.blocks.get(p) != candidate.get(p)}
        added, removed = candidate.keys() - self.blocks.keys(), self.blocks.keys() - candidate.keys()
        if self.v2 and material_only and (added or removed or not changed <= patch.cells or len(changed) > self.policy.max_material_patch):
            raise ToolRejection("edit_budget_exceeded", "Material patch must stay within its occupied mask and local change cap.")
        if self.v2 and any(self.inside.protected[p] for p in removed):
            raise ToolRejection("protected_region_overlap", "The proposed removal intersects protected geometry.")
        self._check_budget(candidate, added, removed, changed, patch)
        validation = functional_report(candidate)
        if not validation["valid"]:
            raise ValueError(f"Transaction failed functional validation: {validation['issues'][:2]}")
        if not changed:
            return {"status": "skipped", "warnings": ["No applicable change in the selected region."]}
        event = {"status": "applied", "changed": len(changed), "added": len(added), "removed": len(removed),
                 "validation": validation, "affected_region": command.region_id, "rollback_available": True,
                 "warnings": [], "positions": sorted(changed)}
        if self.v2:
            event.update(component_id=patch.component["component_id"] if patch.component else None,
                         evidence_ids=patch.evidence, evidence=patch.component["evidence"] if patch.component else None,
                         previous_materials=dict(Counter(self.blocks.get(p, EMPTY) for p in patch.cells)),
                         target_material=command.block_id,
                         current_materials=dict(Counter(candidate.get(p, EMPTY) for p in patch.cells)),
                         occupancy_preserved=not added and not removed)
        self.history.append((self.blocks, event))
        self.blocks = candidate
        self.region_edits[command.region_id] += 1
        if patch.kind == "interior":
            self.removals.update(removed)
        return event

    def _check_evidence(self, command: Command, patch: Patch, material_only: bool) -> None:
        structural = {"place_door", "remove_door", "hollow_interior", "carve_region", "ensure_walkable_floor"}
        threshold = (self.policy.material_confidence if material_only else
                     self.policy.structural_confidence if command.tool in structural else self.policy.localized_confidence)
        if not patch.component or not patch.geometry_metadata or not patch.evidence:
            raise ToolRejection("insufficient_evidence", "A verified component-region association is required.")
        if patch.confidence < threshold:
            raise ToolRejection("insufficient_confidence", f"This operation requires a score of {threshold:.2f}.")
        if not material_only:
            if patch.registered_mask:
                raise ToolRejection("insufficient_support", "This SAM candidate is limited to occupied material replacement.")
            if patch.kind in {"door", "window"} and not patch.geometry_metadata.get("frame_support"):
                raise ToolRejection("insufficient_support", "Functional opening requires verified frame geometry.")
            return
        if patch.kind not in {"wall", "roof", "foundation"}:
            raise ToolRejection("semantic_type_mismatch", "Material replacement requires a solid architectural surface.")
        words = set(re.findall(r"[a-z]+", patch.component["apparent_material"].lower()))
        if (patch.component["evidence"]["status"] != "observed"
                or not words.intersection(self.policy.material_evidence.get(command.block_id, []))):
            raise ToolRejection("unsupported_material", "The selected block lacks an observed compatible material description.")

    def _check_budget(self, candidate: BlockMap, added: set, removed: set, changed: set, patch: Patch) -> None:
        net_added, net_removed = candidate.keys() - self.initial.keys(), self.initial.keys() - candidate.keys()
        total = sum(candidate.get(p) != self.initial.get(p) for p in candidate.keys() | self.initial.keys())
        materials = sum(candidate[p] != self.initial[p] for p in candidate.keys() & self.initial.keys())
        interior_removed = sum(bool(self.inside.removal[p]) for p in net_removed)
        if (max(total, len(changed)) > self.policy.max_total_changes or max(len(added), len(net_added)) > self.policy.max_added
                or max(len(removed), len(net_removed)) > self.policy.max_removed
                or materials > self.policy.max_material_changes or interior_removed > self.policy.max_interior_removed):
            raise ValueError("Change budget exceeded.")
        if patch.kind == "interior" and any(self.inside.protected[p] for p in removed):
            raise ValueError("Hollowing intersects the protected envelope.")
        exterior = len(net_removed & self.shell)
        if 1 - exterior / max(1, len(self.shell)) < self.policy.min_exterior_preservation:
            raise ValueError("Exterior preservation limit exceeded.")
        if min(self._silhouette(candidate).values()) < self.policy.min_exterior_preservation:
            raise ValueError("Silhouette-preservation limit exceeded.")
        non_interior = {p for p in net_removed if not self.inside.removal[p]}
        if (len(net_added) + len(non_interior)) / max(1, len(self.initial)) > self.policy.max_structural_ratio:
            raise ValueError("Structural change limit exceeded.")

    def rollback(self) -> dict:
        if not self.history:
            return {"status": "skipped", "warnings": ["No previous transaction."]}
        previous, event = self.history.pop()
        self.blocks = previous
        event["status"] = "rolled_back"
        result = {"status": "rolled_back", "affected_region": event["affected_region"], "changed": event["changed"]}
        self.rollbacks.append(result)
        return result

    def describe_regions(self) -> dict:
        result = {}
        for key, patch in self.regions.items():
            bounds = np.asarray(sorted(patch.cells))
            result[key] = {"kind": patch.kind, "label": patch.label, "size": len(patch.cells),
                           "confidence": patch.confidence, "facing": patch.facing,
                           "min": bounds.min(axis=0).tolist(), "max": bounds.max(axis=0).tolist(),
                           "materials": dict(Counter(kind(self.blocks.get(p, EMPTY)) for p in patch.cells))}
            if patch.registered_mask:
                result[key]["registered_mask"] = patch.registered_mask
            if patch.geometry_metadata:
                result[key]["geometry"] = patch.geometry_metadata
            if patch.component:
                result[key]["component_id"] = patch.component["component_id"]
        return result

    def call(self, stage: str, command: Command, observe=None) -> dict:
        if len(self.trace) >= self.policy.max_tool_calls:
            return {"status": "skipped", "warnings": ["Tool-call ceiling reached."]}
        status = {"tool": command.tool, "arguments": command.model_dump(mode="json"), "stage": stage}
        try:
            if command.tool in self.tools.get(stage, []) and stage != "observe":
                result = self._transaction(command)
                self.actions.append({**status, "result": result})
            elif command.tool in self.tools["observe"]:
                result = self._observe(command, observe)
            else:
                raise ValueError("Tool is unavailable in the current stage.")
        except (ValueError, KeyError, TypeError) as error:
            result = {"status": "rejected", "warnings": [str(error)], "rollback_available": bool(self.history)}
            if self.v2:
                result["reason_code"] = getattr(error, "code", "validation_failed")
            if command.tool not in self.tools["observe"]:
                self.actions.append({**status, "result": result})
        self.trace.append({**status, **{k: result.get(k) for k in ("status", "changed", "warnings")}})
        return result

    def _observe(self, command: Command, observe) -> dict:
        tool = command.tool
        if tool == "rollback_last_edit":
            return self.rollback()
        if tool == "list_candidate_regions":
            result = self.describe_regions()
        elif tool in {"inspect_region", "inspect_entrance"}:
            patch = self._patch(command)
            positions = np.asarray(sorted(patch.cells))
            result = {"kind": patch.kind, "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist(),
                      "materials": dict(Counter(self.blocks.get(p, EMPTY) for p in patch.cells))}
        elif tool in {"detect_interior", "propose_hollowing_mask"}:
            result = self.inside.report()
        elif tool == "get_building_summary":
            result = BlockGeometry(self.snapshot()).summary()
        elif tool == "get_material_distribution":
            result = self.snapshot().material_distribution()
        elif tool == "select_semantic_material":
            result = {"candidates": self.materials.get(self._patch(command).label, [])}
        elif tool == "validate_reachability":
            if command.position is None or command.target is None:
                raise ValueError("Navigation check requires start and target.")
            result = navigation(self.blocks, self.data.dimensions, tuple(command.position), tuple(command.target),
                                open_wooden_doors=True)
            result.pop("visited_cells")
        elif tool in {"get_edit_diff", "validate_exterior_preservation"}:
            diff = self.diff()
            result = {k: len(v) if isinstance(v, list) else v for k, v in diff.items()}
        elif tool == "validate_door" and command.position is not None:
            issues = validate_door(self.blocks, tuple(command.position))
            result = {"valid": not issues, "issues": issues}
        elif tool.startswith("validate_"):
            result = functional_report(self.blocks)
        elif observe is not None:
            result = observe(command)
        else:
            raise ValueError("No observation source was configured for this tool.")
        return {"status": "observed", "data": result}

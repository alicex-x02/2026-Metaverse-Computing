"""Bounded V4 transactions with shared Minecraft block-state validators."""

from collections import Counter

from src.minecraft.functional_blocks import (
    DIRECTIONS,
    connected_state,
    door_pair,
    full_support,
    functional_report,
    kind,
    resolve,
    shift,
    stair_shape,
)
from src.minecraft.interior import navigation


class Transactions:
    def __init__(self, occupied, protected, limits):
        self.initial = occupied.copy()
        self.blocks = occupied.copy()
        self.protected = protected
        self.limits = limits
        self.log = []
        self.mask = set()

    def commit(self, key, operation, patch, allowed, reason):
        current = self.blocks
        diff = {p: state for p, state in patch.items() if current.get(p) != state}
        row = {"instance_id": key, "operation": operation, "reason": reason, "changed": 0}
        self.log.append(row)
        if not diff:
            row["status"] = "already_appropriate" if patch else "unresolved"
            return row
        if (not diff.keys() <= allowed or diff.keys() & self.mask
                or operation == "material_replacement" and (
                    not diff.keys() <= current.keys() or diff.keys() & self.protected)
                or operation == "interior" and diff.keys() & self.protected
                or len(diff) > self.limits["max_per_component"]
                or len(self.mask) + len(diff) > self.limits["max_material_total"]):
            row.update(status="rejected", reason="transaction_scope_or_budget")
            return row
        draft = current.copy()
        for p, state in diff.items():
            if state is None:
                draft.pop(p, None)
            else:
                draft[p] = state
        validation = functional_report(draft)
        if not validation["valid"]:
            row.update(status="rolled_back", reason="functional_validation", validation=validation)
            return row
        row.update(status="validated", changed=len(diff), delta=[
            {"xyz": p, "before": current.get(p), "after": next_state} for p, next_state in sorted(diff.items())
        ])
        self.mask.update(diff)
        self.blocks = draft
        return row

    def material(self, key, target, region, role):
        sources = self.limits["replaceable_sources"].get(role, [])
        allowed = region & self.blocks.keys() - self.protected
        candidates = {p: resolve(target) for p in allowed if kind(self.blocks[p]) in sources
                      or kind(self.blocks[p]) == target}
        return self.commit(key, "material_replacement", candidates, allowed, "structured_reference_and_surface")

    def functional(self, key, component, target, opening):
        operation = "functional_block_replacement"
        if not opening or not opening.get("verified"):
            return self.commit(key, operation, {}, set(), "opening_not_verified")
        cells = opening["cells"] - self.blocks.keys()
        if cells != opening["cells"]:
            return self.commit(key, operation, {}, set(), "opening_already_occupied")
        patch = {}
        if component == "door" and target in {"minecraft:oak_door", "minecraft:spruce_door"}:
            lower = min(cells, key=lambda p: p[1])
            pair = {lower, shift(lower, (0, 1, 0))}
            if pair <= cells and full_support(self.blocks.get(shift(lower, (0, -1, 0)), "minecraft:air")):
                try:
                    patch = door_pair(self.blocks, lower, target, opening["facing"])
                except ValueError as error:
                    return self.commit(key, operation, {}, set(), str(error))
        if component == "window" and target in {"minecraft:glass", "minecraft:glass_pane",
                                                  "minecraft:gray_stained_glass", "minecraft:gray_stained_glass_pane"}:
            patch = dict.fromkeys(cells, resolve(target))
            if target.endswith("_pane"):
                draft = self.blocks | patch
                patch = {p: connected_state(draft, p) for p in patch}
        return self.commit(key, operation, patch, cells,
                           "validated_window_or_functional_door_adaptation" if patch else "unsupported_opening_or_state")

    def structural(self, key, target, region):
        # A local two-level side profile and direct support are required for stairs.
        patch = {}
        if target in {"minecraft:stone_brick_stairs", "minecraft:brick_stairs", "minecraft:stone_brick_slab"}:
            for p in region - self.protected:
                if (not full_support(self.blocks.get(p, "minecraft:air"))
                        or not full_support(self.blocks.get(shift(p, (0, -1, 0)), "minecraft:air"))):
                    continue
                if shift(p, (0, 1, 0)) in self.blocks:
                    continue
                slopes = [d for d, (x, _, z) in DIRECTIONS.items() if shift(p, (x, 1, z)) in self.blocks
                          and shift(p, (-x, 0, -z)) not in self.blocks
                          and shift(p, (-x, -1, -z)) in self.blocks]
                if len(slopes) == 1 and target.endswith("_stairs"):
                    facing = slopes[0]
                    patch[p] = resolve(target, facing=facing, half="bottom",
                                       shape=stair_shape(self.blocks, p, facing, "bottom"))
        return self.commit(key, "structural_shape_refinement", patch if 0 < len(patch) <= 48 else {},
                           region - self.protected, "slope_profile_required; slab edge height unverified")

    def material_histogram(self, region):
        return dict(Counter(kind(self.blocks[p]) for p in region if p in self.blocks))

    def hollow(self, interior, envelope_protected, entrances, dimensions, max_remove):
        region = interior - envelope_protected - self.protected
        route = next((entry for entry in entrances if entry.get("open", {}).get("reachable")), None)
        if not region or route is None:
            return {"removed": 0, "reason": "no_verified_core_or_reachable_entrance"}
        # Keep any cell that supports another block, including a walking surface.
        patch = {p: None for p in region if p in self.blocks and shift(p, (0, 1, 0)) not in self.blocks}
        if not patch or len(patch) > max_remove:
            return {"removed": 0, "reason": "support_or_removal_limit"}
        draft = {p: state for p, state in self.blocks.items() if p not in patch}
        if not navigation(draft, dimensions, tuple(route["start"]), tuple(route["end"]),
                          open_wooden_doors=True)["reachable"]:
            return {"removed": 0, "reason": "route_would_be_lost"}
        result = self.commit("interior", "interior", patch, region, "verified_internal_core")
        return {"removed": result["changed"], "reason": result["reason"]}

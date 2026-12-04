"""Atomic component material replacement using the shared block-state validator."""

import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from src.agents.grounding.component_assembly import EDIT_TYPES, MATERIAL_ROLES
from src.minecraft.functional_blocks import functional_report, kind, resolve


class ComponentPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_per_component: int = Field(gt=0)
    max_material_total: int = Field(gt=0)
    min_grounding: float = Field(ge=0, le=1)
    replaceable_sources: dict[str, list[str]]


@dataclass
class Transaction:
    record: dict
    before: dict


class ComponentEditor:
    def __init__(self, editor, assembly, policy):
        self.editor = editor
        self.assembly = assembly
        self.policy = policy
        self.transactions = []
        self.events = []
        self.assessed = {}
        self.voxel_provenance = {}
        self.assigned_groups = {}

    def process(self, goal, components, source_ids, *, view_ids=()):
        row = goal.model_dump(mode="json")
        row["state"] = "assessed"
        self.events.append(row)
        component = components.get(goal.component_id)
        reason = None
        if component is None:
            reason = "unknown_component_id"
        elif goal.semantic_type != component["semantic_type"]:
            reason = "semantic_type_mismatch"
        if reason:
            row.update(state="rejected", reason_code=reason)
            return row
        self.assessed[goal.component_id] = row
        if goal.operation == "defer":
            row.update(state="unresolved", reason_code="planner_deferred")
            return row
        role = MATERIAL_ROLES.get(goal.region_scope)
        if role is None or goal.semantic_type not in EDIT_TYPES[goal.region_scope]:
            reason = "incompatible_scope"
        elif goal.region_scope in self.assigned_groups and self.assigned_groups[goal.region_scope] != goal.component_id:
            reason = "scope_already_claimed"
        elif goal.confidence < self.policy.min_grounding or not goal.preserve_geometry or not goal.preserve_openings:
            reason = "insufficient_grounding_or_protection"
        elif (component["evidence"]["status"] != "observed" or not set(goal.evidence_ids) <= source_ids | set(view_ids)
              or not set(goal.evidence_ids) & source_ids & set(component["evidence_ids"])):
            reason = "unsupported_reference"
        else:
            words = set(re.findall(r"[a-z]+", component["apparent_material"].lower()))
            evidence = self.editor.policy.material_evidence.get(goal.target_material, [])
            if goal.target_material not in self.editor.materials.get(role, []) or not words.intersection(evidence):
                reason = "unsupported_target_material"
        if reason:
            row.update(state="rejected", reason_code=reason)
            return row
        self.assigned_groups[goal.region_scope] = goal.component_id
        group = self.assembly.groups[goal.region_scope]
        mask = group.accepted
        if not mask:
            row.update(state="unresolved", reason_code="no_validated_surface")
            return row
        sources = self.policy.replaceable_sources[role]
        current = self.editor.blocks
        proposed = {p for p in mask if kind(current[p]) in sources and kind(current[p]) != goal.target_material}
        row.update(validated_voxels=len(mask), mismatch_before=len(proposed),
                   previous_materials=self.assembly.histogram(mask))
        if not proposed:
            same = sum(kind(current[p]) == goal.target_material for p in mask)
            row.update(state="already_appropriate" if same == len(mask) else "unresolved",
                       reason_code=None if same == len(mask) else "no_policy_eligible_mismatches",
                       changed=0, mismatch_after=0)
            return row
        result = current.copy()
        state = resolve(goal.target_material)
        for p in proposed:
            result[p] = state
        changed_total = sum(result[p] != self.editor.initial[p] for p in result)
        if len(proposed) > self.policy.max_per_component or changed_total > self.policy.max_material_total:
            row.update(state="rejected", reason_code="component_material_budget")
            return row
        validation = functional_report(result)
        if result.keys() != self.editor.initial.keys() or not validation["valid"]:
            row.update(state="rejected", reason_code="functional_or_occupancy_validation")
            return row
        row.update(state="applied", change_mask=sorted(proposed), changed=len(proposed), mismatch_after=0,
                   materials_after=self.assembly.histogram(mask, result), validation=validation)
        self.transactions.append(Transaction(row, current))
        self.editor.blocks = result
        agreement = proposed & group.sam_cells & group.geometry_cells
        self.voxel_provenance.update({p: {"component_id": goal.component_id,
                                         "basis": "geometry_sam_agreement" if p in agreement else
                                         "sam_direct" if p in group.sam_cells else "geometry_only"} for p in proposed})
        return row

    def rollback(self, component_id):
        """Rollback a disjoint component, keeping other transactions in place."""
        restored = False
        for transaction in reversed(self.transactions):
            if transaction.record["component_id"] != component_id or transaction.record["state"] != "applied":
                continue
            for pos in transaction.record["change_mask"]:
                self.editor.blocks[pos] = transaction.before[pos]
                self.voxel_provenance.pop(pos, None)
            transaction.record["state"] = "rolled_back"
            restored = True
        if restored:
            assert functional_report(self.editor.blocks)["valid"]
        return restored

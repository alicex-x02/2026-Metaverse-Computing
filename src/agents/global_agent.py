"""Single scene-wide semantic agent with exact component-level transactions."""

import csv
from typing import Literal

import numpy as np
from pydantic import Field

from src.agents.component_editor import ComponentEditor, ComponentPolicy
from src.agents.functional_agent import (
    FunctionalAgent,
    LiveDecision,
    image_input,
    json_lines,
    normalize_evidence,
)
from src.agents.grounding.component_assembly import Assembly, bbox
from src.agents.grounding.identity import PerceptionV2, SemanticType, component_registry
from src.agents.semantic_editing import Structured
from src.experiments.artifacts import write_json
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult
from src.geometry.editing_preview import montage, render_view
from src.minecraft.functional_blocks import functional_report, kind


class Goal(Structured):
    component_id: str
    semantic_type: SemanticType
    operation: Literal["replace_component_material", "defer"]
    region_scope: Literal["main_wall", "raised_wall", "main_roof", "raised_roof", "none"]
    target_material: str | None
    preserve_openings: bool
    preserve_geometry: bool
    confidence: float = Field(ge=0, le=1)
    evidence_ids: list[str]
    reason: str


class Inspection(Structured):
    tool: Literal["list_sam_regions", "list_component_regions", "inspect_sam_region",
                  "get_sam_region_preview", "get_sam_geometry_overlap", "inspect_component_coverage"]
    identifier: str


class GlobalPlan(Structured):
    goals: list[Goal] = Field(max_length=18)
    inspections: list[Inspection] = Field(max_length=3)


class GlobalReview(Structured):
    verdict: Literal["accept", "refine", "stop"]
    observations: list[str] = Field(max_length=8)
    revised_goals: list[Goal] = Field(max_length=5)
    rollback_component_ids: list[str] = Field(max_length=4)


class GlobalAgent(FunctionalAgent):
    def __init__(self, context):
        super().__init__(context)
        config = read_yaml(context.root / self.opts["component_policy"])
        self.assembly = Assembly(self.editor)
        self.batch = ComponentEditor(self.editor, self.assembly, ComponentPolicy.model_validate(config))
        self.inspected = set()
        self.inspection_log = []
        self.reviews = []
        self.seen = set()

    @staticmethod
    def _mask(cells):
        return np.asarray(sorted(cells), dtype=int).reshape(-1, 3)

    def _overlay(self, data, masks, label, view="isometric"):
        file = self.output / f"{label}.png"
        render_view(data, view, file, self.colors, masks={k: self._mask(v) for k, v in masks.items() if v})
        return file

    def prepare_offline(self):
        initial = self._snapshot(self.output / "initial", all_views=True)
        groups = self.assembly.groups
        overlay = self._overlay(self.context.initial, {k: g.accepted for k, g in groups.items()}, "component_assembly")
        overlay_back = self._overlay(self.context.initial, {k: g.accepted for k, g in groups.items()},
                                     "component_assembly_back", "back")
        self._overlay(self.context.initial, {"occluded or ambiguous ownership": self.assembly.conflicting,
                      "protected openings and frame band": self.assembly.protected_openings}, "component_conflicts")
        local = {k: p.cells for k, p in self.editor.regions.items() if not p.registered_mask}
        self._overlay(self.context.initial, dict(list(local.items())[:20]), "local_geometry_regions")
        summaries = self.assembly.summaries()
        write_json(self.output / "environment_observation.json", {
            "building": self.editor.geometry.summary(), "surface_groups": summaries,
            "sam_registry": self.assembly.sam_registry, "interior": self.editor.inside.report(),
        })
        write_json(self.output / "sam_region_registry.json", self.assembly.sam_registry)
        (self.output / "sam_previews").mkdir()
        np.savez_compressed(self.output / "component_masks.npz", **{k: self._mask(g.accepted) for k, g in groups.items()},
                            conflicts=self._mask(self.assembly.conflicting),
                            protected_openings=self._mask(self.assembly.protected_openings))
        return initial, overlay, overlay_back

    def _inspect(self, items):
        images = []
        for item in items:
            try:
                answer = self.assembly.inspect(item.tool, item.identifier)
            except KeyError:
                self.inspection_log.append({**item.model_dump(), "status": "unknown_inspection_id"})
                continue
            keys = set(answer) if item.tool == "list_sam_regions" else {item.identifier} & self.assembly.sam_registry.keys()
            self.inspected.update(keys)
            self.inspection_log.append({**item.model_dump(), "status": "observed", "result": answer})
            if item.tool == "get_sam_region_preview":
                path = self.output / answer["preview"]
                view = next((v for v in answer["views"] if v in {"front", "back", "left", "right", "top"}), "isometric")
                render_view(self.editor.snapshot(), view, path, self.colors,
                            masks={item.identifier: self._mask(self.editor.regions[item.identifier].cells)})
                images.append(path)
        return images

    def _apply(self, goals, source_ids):
        for goal in goals:
            key = (goal.component_id, goal.operation, goal.region_scope, goal.target_material, goal.confidence,
                   tuple(sorted(goal.evidence_ids)), goal.preserve_geometry, goal.preserve_openings)
            if key in self.seen:
                continue
            self.seen.add(key)
            self.batch.process(goal, self.components, source_ids, view_ids={"front", "back", "isometric"})

    def _completion(self):
        rows = []
        for key, component in self.components.items():
            action = self.batch.assessed.get(key, {})
            scope = action.get("region_scope")
            group = self.assembly.groups.get(scope)
            target = action.get("target_material")
            origin = self.editor.initial
            current = self.editor.blocks
            states = group.accepted if group else set()
            relevant = [name for name, candidate in self.assembly.summaries().items()
                        if component["semantic_type"] in candidate["compatible_types"]]
            policy_source = self.batch.policy.replaceable_sources.get("roof" if scope and scope.endswith("roof") else "wall", [])
            changed = {p for p, item in self.batch.voxel_provenance.items() if item["component_id"] == key}
            candidate_regions = list(group.geometry) + list(group.sam) if group else sorted({
                region for name in relevant for region in self.assembly.groups[name].geometry})
            status = action.get("state", "unresolved")
            if changed:
                status = "partially_edited" if group.protected or group.conflicts else "completed"
            rows.append({"component_id": key, "semantic_type": component["semantic_type"], "name": component["display_name"],
                         "parent": "building", "priority": "high" if component["semantic_type"] in
                         {"wall", "roof", "tower", "spire", "dome", "entrance", "door", "window"} else "normal",
                         "status": status, "assessed": bool(action), "scope": scope, "candidate_voxels": len(group.candidate) if group else 0,
                         "validated_voxels": len(states), "edited_voxels": len(changed),
                         "existing_appropriate": sum(kind(origin[p]) == target for p in states),
                         "unresolved_voxels": len(group.candidate-states) if group else None,
                         "mismatch_before": sum(kind(origin[p]) in policy_source and kind(origin[p]) != target for p in states)
                         if target else None,
                         "mismatch_after": sum(kind(current[p]) in policy_source and kind(current[p]) != target for p in states)
                         if target else None,
                         "candidate_region_count": len(candidate_regions), "accepted_region_count": len(group.geometry)+len(group.sam)
                         if group and action.get("reason_code") is None else 0,
                         "candidate_regions": candidate_regions, "geometry_regions": list(group.geometry) if group else [],
                         "sam_regions": list(group.sam) if group else [], "evidence_ids": component["evidence_ids"],
                         "reason": action.get("reason", "No supported component goal was produced"),
                         "reason_code": action.get("reason_code", None if action else "planner_omitted"),
                         "last_action": action.get("operation")})
        return rows

    def run(self):
        ctx, out = self.context, self.output
        initial, overlay, overlay_back = self.prepare_offline()
        if ctx.config.mode != "live":
            return ExperimentResult(final=ctx.initial, actions=[], model_usage={"requests": 0, "cost_usd": None})
        files = [{"id": f"S{i+1}", "file": path.name} for i, path in enumerate(self.references)]
        source_ids = {row["id"] for row in files}
        if not source_ids:
            raise ValueError("Global editing requires a source reference.")
        source_images = tuple(image_input(p) for p in self.references)
        images = source_images + tuple(image_input(p) for p in (initial["front"], initial["back"], initial["isometric"]))
        decision = self.decision = LiveDecision(ctx, self.editor.policy, out)
        semantic = decision.request("perception", self._prompt("perception", {
            "source": files, "views": ["front", "back", "isometric"], "geometry_groups": list(self.assembly.groups),
        }), PerceptionV2, images)
        corrections = normalize_evidence(semantic, source_ids | {"front", "back", "isometric"})
        self.components = component_registry(semantic)
        write_json(out / "semantic_perception.json", semantic.model_dump(mode="json"))
        write_json(out / "semantic_evidence_corrections.json", corrections)
        before = self.assembly.summaries()
        compact_sam = {key: [r["hypothesis"], r["origin"], r["voxels"], r["multi_view_voxels"], r["groups"]]
                       for key, r in self.assembly.sam_registry.items()}
        planner = decision.request("component_planning", self._prompt("planning", {
            "components": self.components, "validated_surface_groups": before,
            "sam_registry_fields": ["role", "origin", "voxels", "multi_view_voxels", "groups"],
            "sam_registry": compact_sam, "editable_materials": {k: self.editor.materials[k] for k in ("wall", "roof")},
            "eligible_source_materials": self.batch.policy.replaceable_sources,
            "inspectable_tools": list(Inspection.model_json_schema()["properties"]["tool"]["enum"]),
        }), GlobalPlan, images + (image_input(overlay), image_input(overlay_back)))
        write_json(out / "global_edit_plan.json", planner.model_dump(mode="json"))
        extra = self._inspect(planner.inspections)
        self._apply(planner.goals, source_ids)
        for iteration in range(self.editor.policy.max_feedback_iterations + 1):
            now = self._snapshot(out / f"feedback_{iteration}")
            completions = self._completion()
            try:
                review = decision.request("component_critic", self._prompt("critic", {
                    "components": completions, "validation": functional_report(self.editor.blocks),
                    "inspection_results": [{k: v for k, v in row.items() if k != "result"} | {
                        "result": row.get("result") if row["tool"] != "list_sam_regions" else list(self.assembly.sam_registry)
                    } for row in self.inspection_log],
                    "conflicts": len(self.assembly.conflicting), "surface_groups": self.assembly.summaries(),
                    "eligible_source_materials": self.batch.policy.replaceable_sources,
                }), GlobalReview, source_images + tuple(image_input(p) for p in (
                    initial["isometric"], now["front"], now["isometric"], *extra[:1])))
            except (ValueError, RuntimeError) as error:
                self.halt = str(error)
                break
            self.reviews.append(review.model_dump(mode="json"))
            for identifier in review.rollback_component_ids:
                self.batch.rollback(identifier)
            if review.verdict != "refine" or iteration >= self.editor.policy.max_feedback_iterations:
                break
            self._apply(review.revised_goals, source_ids)
        return self._export(before, initial, decision)

    def _export(self, before, initial, decision):
        out, batch, editor = self.output, self.batch, self.editor
        after = self.assembly.summaries()
        completion = self._completion()
        final = self._snapshot(out / "final", all_views=True)
        montage([("Before", initial["isometric"]), ("After", final["isometric"])], out / "before_after_comparison.png", 2, 550, 400)
        diff = editor.diff()
        coords = {tuple(p) for p in diff["material_changes"]}
        assert coords == batch.voxel_provenance.keys()
        functional = functional_report(editor.blocks)
        navigation = self._navigate()
        interior = editor.inside.report() | {"removed_interior_blocks": 0, "protected_exterior_removed": 0}
        conflicts = {"inter_component": sorted(self.assembly.conflicting),
                     "protected_opening_band": sorted(self.assembly.protected_openings),
                     "foundation": sorted(self.assembly.foundation)}
        edited_scopes = {r["region_scope"] for r in batch.events if r["state"] == "applied"}
        region_usage = {}
        for key, row in self.assembly.sam_registry.items():
            count = len(editor.regions[key].cells & coords)
            eligible = set().union(*(self.assembly.groups[g].sam.get(key, set()) & self.assembly.groups[g].accepted
                                     for g in edited_scopes))
            region_usage[key] = {"available": True, "inspected": key in self.inspected,
                                 "incorporated": bool(row["groups"]), "contributed_edited_voxels": len(eligible & coords),
                                 "raw_overlap_edited_voxels": count,
                                 "unused_reason": None if eligible & coords else "no_approved_edit_on_supported_voxels"}
        usage = decision.usage()
        outside = len(coords - set().union(*(g.accepted for g in self.assembly.groups.values())))
        protected = len(coords & self.assembly.protected_openings)
        validation = {"valid": functional["valid"] and not diff["added"] and not diff["removed"] and not outside and not protected,
                      "functional_blocks": functional, "interior": interior, "navigation": navigation,
                      "minecraft_in_game": "not_tested", "exterior_preservation_proxy": diff["exterior_preservation"],
                      "protected_opening_changes": protected, "changes_outside_masks": outside}
        registry = {}
        for row in completion:
            key = row["component_id"]
            scope = row["scope"]
            group = self.assembly.groups.get(scope)
            registry[key] = {**self.components[key], **row, "mask": f"component_masks.npz#{scope}" if group else None,
                             "bounds": bbox(group.accepted) if group else None,
                             "orientation": after[scope]["orientation"] if group else [],
                             "excluded_conflicts": len(group.conflicts) if group else 0,
                             "histogram": after[scope]["materials"] if group else {},
                             "grounding_uncertainty": "publisher camera unregistered"}
        provenance = [{"xyz": p, **info} for p, info in sorted(batch.voxel_provenance.items())]
        for name, value in {
            "global_component_registry": registry, "component_region_provenance": provenance,
            "component_conflicts": conflicts, "component_completion": completion,
            "component_material_before": before, "component_material_after": after,
            "component_edit_transactions": batch.events, "sam_region_utilization": region_usage,
            "global_validation_report": validation, "edit_diff": diff, "functional_blocks_report": functional,
            "interior_hollowing_report": interior, "navigation_report": navigation,
            "visual_improvement_evaluation": {"independent_review": "pending", "critic": self.reviews,
                                              "policy_mismatch_is_proxy": True, "halt": self.halt},
        }.items():
            write_json(out / f"{name}.json", value)
        with (out / "component_completion_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["component_id", "semantic_type", "name", "priority", "status", "validated_voxels",
                      "edited_voxels", "mismatch_before", "mismatch_after", "reason_code"]
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(completion)
        json_lines(out / "tool_results.jsonl", self.inspection_log)
        json_lines(out / "critic_feedback.jsonl", self.reviews)
        return ExperimentResult(final=editor.snapshot(), actions=batch.events, model_usage=usage, validation={"agent": validation})

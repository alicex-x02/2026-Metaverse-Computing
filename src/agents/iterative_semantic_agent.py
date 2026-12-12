"""Persistent semantic refinement using the actual accepted parent building."""

import csv
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from src.agents.editing_v4 import Transactions
from src.agents.functional_agent import FunctionalAgent, LiveDecision, image_input
from src.agents.functional_tools import EditPolicy, FunctionalEditor
from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.grounding.component_assembly import Assembly
from src.agents.grounding.iterative_v5 import fuse, sam_candidates
from src.agents.grounding.semantic_v4 import (
    MobileSAM,
    bmask,
    opening_hypothesis,
    surface,
)
from src.agents.observation.registered_v5 import Observer, check_localization
from src.agents.refinement_v5 import (
    OPENINGS,
    checkpoint_stage,
    commit_checkpoint,
    content_hash,
    initialize,
    restore,
    resume_chain,
    retrieve,
    select,
    stop_reason,
)
from src.agents.semantic_v4 import Intent, Localization, material_candidates
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.budget import M21_PHASE, M22_PHASE
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult, StrictConfig
from src.geometry.editing_preview import render_view
from src.geometry.spatial_scale import SpatialScale
from src.minecraft.functional_blocks import functional_report, kind
from src.minecraft.interior import virtual_interior_mask


class ViewChoice(StrictConfig):
    instance_id: str
    view: str
    reason: str


class ViewPlan(StrictConfig):
    choices: list[ViewChoice] = Field(max_length=4)


class Localized(StrictConfig):
    observation_id: str
    box: list[float] = Field(min_length=4, max_length=4)
    positive: list[float] = Field(min_length=2, max_length=2)
    negative: list[list[float]] = Field(max_length=3)
    confidence: str
    evidence: str


class LocationPlan(StrictConfig):
    locations: list[Localized] = Field(max_length=4)


class EditChoice(Intent):
    grounding_id: str


class EditPlan(StrictConfig):
    intents: list[EditChoice] = Field(max_length=4)


class Critic(StrictConfig):
    observation: str
    unresolved_instances: list[str] = Field(max_length=5)
    remaining_evidence: str


def xyz(cells):
    return sorted(map(list, cells))


def audit_quality(blocks, evidence, initial, palette):
    correct = 0
    roles = {}
    for name, (mask, targets) in evidence.items():
        if not targets or not mask:
            continue
        best = targets[0]
        matched = sum(kind(blocks.get(p, "minecraft:air")) == best for p in mask)
        roles[name] = {"cells": len(mask), "preferred_palette_matches": matched, "preferred": best}
        correct += matched
    check = functional_report(blocks)
    return {"score": correct + 35 * (check["valid_door_count"] + check["valid_window_region_count"]),
            "rubric": "preferred structured palette matches + 35 per valid functional installation",
            "roles": roles, "valid": check["valid"], "functional_blocks": check,
            "occupancy_iou": len(blocks.keys() & initial.keys()) / max(1, len(blocks.keys() | initial.keys())),
            "independent_accuracy": None, "palette_size": len(palette)}


class IterativeAgent(FunctionalAgent):
    def __init__(self, context):
        super().__init__(context, regions={})
        self.output = context.output_dir
        self.sam = context.config.method == "llm_sam"
        self.decision = None
        self.limits = read_yaml(context.root / self.opts["component_policy"])
        self.references = self.references[:1]
        self.fixed_geometry = context.budget_phase == M21_PHASE
        self.restrict_functional = self.fixed_geometry or context.budget_phase == M22_PHASE
        if self.fixed_geometry:
            for key in ("max_per_component", "max_material_total"):
                self.limits[key] = SpatialScale(2).area(self.limits[key])

    def ask(self, iteration, name, schema, payload, images):
        return self.decision.request(f"i{iteration:03}_{name}", self._prompt(name, payload), schema, images)

    def run_identity(self, initial_hash, entry_file):
        cfg = load_json(self.output / "run_config.json")
        return {"initial_sha256": initial_hash, "method": self.context.config.method, "model": self.context.model.model_id,
                "source_perception_sha256": sha256_file(entry_file), "references": [sha256_file(p) for p in self.references],
                "implementation": {**cfg["agent_code_sha256"], **{name: sha256_file(self.context.root / name)
                    for name in ("src/geometry/editing_preview.py", "scripts/run_sam_segmentation.py")}},
                "prompts": cfg["prompt_hashes"],
                "configuration": sha256_file(self.context.root / self.context.config.semantic_agent),
                "policy": cfg["policy_sha256"], "component_policy": sha256_file(self.context.root / self.opts["component_policy"])}

    def source(self):
        if self.context.budget_phase == M22_PHASE:
            index = self.context.root/'outputs/reports/m22-generalization/experiment_matrix.json'
            rows = load_json(index)
            prior = next(row for row in rows if row['scene'] == self.context.scene.scene_id and row['method'] == 'v4')
            archive = Path(prior['run'])
            identity = load_json(archive/'shared_evidence.json')
            actual = (sha256_file(self.context.working_input/'block_data.npz'),
                      [sha256_file(path) for path in self.references], self.context.model.model_id)
            if (identity['initial_sha256'], identity['reference_sha256'], identity['model']) != actual:
                raise ValueError('M-22 V5 requires scene-specific V4 perception on the exact Baseline.')
            return archive/'component_registry.json'
        if shared := self.context.config.shared_perception:
            folder = self.context.root / shared
            identity = load_json(folder / "perception_manifest.json")
            expected = {"initial_sha256": sha256_file(self.context.working_input / "block_data.npz"),
                        "reference_sha256": [sha256_file(p) for p in self.references],
                        "model": self.context.model.model_id, "reasoning": self.context.model.reasoning_effort}
            artifact = folder / "component_registry.json"
            if (any(identity.get(key) != value for key, value in expected.items())
                    or identity.get("registry_sha256") != sha256_file(artifact)):
                raise ValueError("Shared perception does not match the model, Baseline, or publisher reference.")
            return artifact
        index = load_json(self.context.root / self.opts["reference_experiment"])
        archive = self.context.root / index["runs"]["V4 boxes"]
        artifact = archive / "component_registry.json"
        reference = load_json(archive / "shared_evidence.json")["reference_sha256"]
        if reference[:1] != [sha256_file(p) for p in self.references]:
            raise ValueError("V5 cannot reuse perception for a different publisher reference.")
        return artifact

    def assemble(self, data, policy):
        inside = virtual_interior_mask(data)
        patches = surface_candidates(data, self.context.palette, inside, scale=SpatialScale(2 if self.fixed_geometry else 1))
        return Assembly(FunctionalEditor(data, patches, policy, {}, {}))

    def inventory(self, observer, assembly, keys, memory):
        inventory, targets = {}, {}
        for key in keys:
            entry = memory["semantic"][key]
            role = entry["structural_role"]
            group = assembly.groups.get(role)
            targets[key] = group.accepted if group else set()
            if entry["semantic_type"] in OPENINGS:
                names = ("front", "back", "left", "right")
                targets[key] = set().union(*(patch.cells for patch in assembly.editor.regions.values()
                                             if patch.kind == entry["semantic_type"]))
            elif role.endswith("roof"):
                names = ("isometric", "opposite_isometric", "raised_roof", "top")
            else:
                names = ("front", "back", "left", "right", "isometric", "opposite_isometric")
            used = memory["tasks"][key]["views"]
            remaining = [name for name in names if name not in used]
            inventory[key] = observer.inventory(remaining, targets[key])
        return inventory, targets

    def observation(self, number, stage, data, state_hash, geometry, keys, memory):
        observer = Observer(stage, data, self.context.palette, state_hash)
        inventory, targets = self.inventory(observer, geometry, keys, memory)
        compact = retrieve(memory, keys)
        plan = self.ask(number, "observation_planning", ViewPlan, {
            "memory": compact, "available_views": inventory, "state_sha256": state_hash,
        }, (self.reference,)) if any(inventory.values()) else ViewPlan(choices=[])
        choices, payload, paths = {}, {}, []
        offered = {x.instance_id: x for x in plan.choices}
        for i, key in enumerate(keys, 1):
            options = inventory[key]
            if not options:
                continue
            choice = offered.get(key)
            name = choice.view if choice and choice.view in options else max(
                options, key=lambda k: (options[k]["visible_target_proxy"] or 0, options[k]["visible_building"]))
            oid = f"o{i:02}"
            semantic = memory["semantic"][key]
            detail = semantic["semantic_type"] in OPENINGS
            path, view, transform, info = observer.observe(name, oid, targets[key], detail)
            info.update(requested=choice.view if choice else None, target=key,
                        selection_reason=choice.reason if choice and choice.view == name else "deterministic view inventory fallback",
                        visibility=options[name], reused=False)
            choices[oid] = (info, view, transform, path)
            memory["tasks"][key]["views"].append(name)
            memory["tasks"][key]["attempts"] += 1
            paths.append(image_input(path))
            payload[oid] = {"target": key, "view": name, "component": semantic["name"],
                            "type": semantic["semantic_type"], "role": semantic["structural_role"],
                            "description": semantic["shape"], "image_size": transform.size,
                            "previous_failures": compact[key]["failures"]}
        write_json(observer.observations / "views.json", observer.manifest)
        write_json(stage / "observation_index.json", {oid: value[0] for oid, value in choices.items()})
        return observer, choices, payload, paths, plan

    def grounding(self, number, stage, observer, observations, payload, paths, assembly, memory):
        localized = self.ask(number, "localization", LocationPlan, {
            "ordered_observations": payload, "shared_reference_id": "reference_01",
        }, (self.reference, *paths)) if observations else LocationPlan(locations=[])
        by_id, pending, local_boxes = {}, {}, {}
        occupied = observer.occupied
        occ_hash = object_hash(xyz(occupied))
        for loc in localized.locations:
            oid = loc.observation_id
            if oid not in observations or oid in by_id:
                continue
            info, view, transform, path = observations[oid]
            key = info["target"]
            item = memory["semantic"][key]
            role = item["structural_role"]
            opening = item["semantic_type"] in OPENINGS
            values = {"instance_id": key, "observation_id": oid, "view": info["view"], "geometry": [], "sam": [],
                      "opening": None, "state_sha256": info["state_sha256"], "occupancy_sha256": occ_hash,
                      "grounding_id": f"g{number:03}_{oid}", "sam_status": "sam_unavailable"}
            by_id[oid] = values
            try:
                # The V4 validation schema checks normalized coordinates and click membership before pixels.
                spec = Localization.model_validate({"instance_id": key, "view": "front",
                                                   **loc.model_dump(exclude={"observation_id"})})
                if spec.confidence == "low":
                    raise ValueError("low_model_confidence")
                prompt = transform.prompt(spec)
                reason = check_localization(view, prompt, occupied, role, item["semantic_type"])
                if reason:
                    raise ValueError(reason)
                mask = bmask(view.pixels.shape, prompt["box"])
                values["geometry"] = xyz(surface(view, mask, occupied, role))
                values["prompt"] = prompt
                values["parent_box"] = [transform.parent_from_normalized(spec.box[:2]),
                                        transform.parent_from_normalized(spec.box[2:])]
                local_boxes[oid] = mask
                if self.sam:
                    pending[oid] = {oid: prompt}
                with Image.open(path) as raw:
                    overlay = raw.copy()
                draw = ImageDraw.Draw(overlay)
                draw.rectangle(prompt["box"], outline="#ef4556", width=3)
                for x, y, positive in prompt["points"]:
                    draw.ellipse((x-4, y-4, x+4, y+4), fill="#02d896" if positive else "#ef4556")
                overlay.save(stage / f"{oid}_prompt.png")
                if opening:
                    values["opening"] = opening_hypothesis(view, mask, prompt, occupied, item["semantic_type"])
            except ValueError as error:
                values["rejected"] = str(error).splitlines()[0]
        raw_run = MobileSAM(self.opts["sam_revision"]).segment(observer.observations, pending) if pending else {"masks": []}
        for row in raw_run["masks"]:
            oid = row["label"]
            values = by_id[oid]
            info, view, _, _ = observations[oid]
            if any(row[namespace] != info[namespace] for namespace in
                   ("image_sha256", "visibility_sha256", "camera_sha256")):
                raise ValueError("SAM input does not match this registered crop.")
            item = memory["semantic"][values["instance_id"]]
            row["opening"] = item["semantic_type"] in OPENINGS
            mask, attempts = sam_candidates(observer.observations, row, view, values["prompt"])
            values.update(sam_attempts=attempts, sam_status="sam_valid" if mask is not None else "sam_failed")
            if mask is not None:
                values["sam"] = xyz(surface(view, mask, occupied, item["structural_role"]))
                if row["opening"]:
                    candidate = opening_hypothesis(view, mask, values["prompt"], occupied, item["semantic_type"])
                    if candidate.get("verified") and (not values["opening"].get("verified")
                                                       or candidate["cells"] == values["opening"]["cells"]):
                        values["opening"] = candidate
                    elif candidate.get("verified") and values["opening"].get("verified"):
                        values["opening"]["verified"] = False
                        values["opening"]["reason"] = "conflicting_verified_opening_masks"
        for oid, (info, *_rest) in observations.items():
            if oid not in by_id:
                memory["failures"].append({"instance_id": info["target"], "view": info["view"],
                                           "reason": "model_unresolved", "iteration": number})
                continue
            row = by_id[oid]
            if row["opening"]:
                row["opening"] = {k: xyz(v) if isinstance(v, set) else v for k, v in row["opening"].items()}
            memory["spatial"].setdefault(row["instance_id"], []).append(row)
            failures = [row.get("rejected"), (row.get("opening") or {}).get("reason")]
            failures.extend(x["reason"] for x in row.get("sam_attempts", []))
            for reason in filter(None, failures):
                memory["failures"].append({"instance_id": row["instance_id"], "observation_id": oid,
                                           "view": info["view"], "reason": reason, "iteration": number})
        write_json(stage / "localization.json", localized.model_dump(mode="json"))
        write_json(stage / "sam_inference.json", raw_run)
        return by_id, occ_hash, raw_run.get("runtime_seconds", 0)

    def make_regions(self, assembly, current, state_hash, geometry_hash, evidence, memory):
        result = {}
        protected = assembly.protected_openings | assembly.foundation
        for records in memory["spatial"].values():
            for row in records:
                if row["occupancy_sha256"] == geometry_hash:
                    protected |= set(map(tuple, (row.get("opening") or {}).get("frame", ())))
        for row in evidence.values():
            key = row["instance_id"]
            role = memory["semantic"][key]["structural_role"]
            group = assembly.groups.get(role)
            geometry = group.accepted if group else set()
            fused = fuse(memory["spatial"][key], geometry, set(current), geometry_hash, state_hash, protected)
            seed = fused["geo"] | fused["agreement"]
            complete = geometry if len(seed) >= max(10, int(len(geometry) * .025)) else seed
            other_geometry = set().union(*(group.accepted for alias, group in assembly.groups.items() if alias != role))
            independent = fused["independent"] - other_geometry if geometry else set()
            independent = {p for p in independent if any(
                tuple(p[d] + (step if d == axis else 0) for d in range(3)) in geometry
                for axis in range(3) for step in (-1, 1))}
            accepted = (complete | independent) - protected
            basis = ("corroborated" if fused["agreement"] else "geometry_fallback" if self.sam and accepted
                     else "geometry_valid" if accepted else "unresolved")
            opening = row["opening"]
            if opening and opening["cells"]:
                opening = {k: set(map(tuple, v)) if k in {"frame", "cells", "supports", "occupied_on_plane"} else v
                           for k, v in opening.items()}
            result[key] = {"basis": basis, "source": row["grounding_id"], "opening": opening, "accepted": accepted,
                           "geometry_agreement": fused["agreement"], "direct_geometry": fused["geo"],
                           "direct_sam": fused["sam"], "sam_only_proposed": fused["potential"],
                           "sam_only_accepted": independent, "multi_view": fused["multi_view"],
                           "cam_by_voxel": fused["directions"]}
        return result, protected

    def apply(self, plan, region, tx, memory, iteration):
        for goal in plan.intents:
            key = goal.instance_id
            comp = memory["semantic"].get(key)
            grounded = region.get(key)
            allowed = (comp and grounded and goal.grounding_id == grounded["source"] and goal.evidence_ids
                       and set(goal.evidence_ids) <= set(comp["evidence_ids"]))
            task = memory["tasks"].get(key)
            if not allowed or task["status"] == "completed":
                tx.log.append({"instance_id": key, "operation": goal.operation, "status": "rejected", "changed": 0,
                               "reason": "invalid_reference_or_grounding_id" if not allowed else "completed_objective"})
                continue
            rc = grounded["accepted"]
            role = comp["structural_role"]
            options = material_candidates(comp, self.context.palette)
            if goal.operation == "material_replacement" and goal.material in options and rc:
                if goal.material in [h.get("material") for h in task["history"][:-1]] and goal.material != task["target"]:
                    row = {"instance_id": key, "operation": goal.operation, "status": "rejected", "changed": 0,
                           "reason": "material_oscillation"}
                    tx.log.append(row)
                else:
                    row = tx.material(key, goal.material, rc, "roof" if role.endswith("roof") else "wall")
            elif goal.operation == "functional_block_replacement":
                row = tx.functional(key, comp["semantic_type"], goal.material, grounded["opening"])
            elif goal.operation == "structural_shape_refinement" and role.endswith("roof") and rc:
                row = tx.structural(key, goal.material, rc)
            else:
                row = {"instance_id": key, "operation": goal.operation, "status": "unresolved", "changed": 0,
                       "reason": "no_supported_mutation"}
                tx.log.append(row)
            row.update(material=goal.material, iteration=iteration, grounding_id=goal.grounding_id,
                       reference_evidence_ids=goal.evidence_ids, grounding_basis=grounded["basis"],
                       transaction_id=f"t{iteration:03}_{len(tx.log):02}", sam_only_edits=sum(
                           tuple(delta["xyz"]) in grounded["sam_only_accepted"] for delta in row.get("delta", [])))

    def run(self):
        if not self.references:
            raise ValueError("Missing verified publisher reference.")
        self.reference = image_input(self.references[0])
        ceiling = self.context.config.max_iterations or self.opts["max_iterations"]
        policy = EditPolicy.model_validate({**read_yaml(self.context.root / self.opts["policy"]),
                                            "max_output_tokens": (self.context.model.max_output_tokens if self.restrict_functional
                                                                  else self.opts["output_token_ceiling"]),
                                            "max_requests": 8 * ceiling})
        self.decision = LiveDecision(self.context, policy, self.output)
        start_file = self.context.working_input / "block_data.npz"
        archived = self.source()
        identity = self.run_identity(sha256_file(start_file), archived)
        start = self.context.initial
        fixed = self.assemble(start, policy)
        original = fixed.editor.initial
        entries = load_json(archived)
        memory = initialize(entries)
        score_masks = {role: (group.accepted, next((material_candidates(comp, self.context.palette)
                       for comp in entries.values() if comp["structural_role"] == role
                       and material_candidates(comp, self.context.palette)), [])) for role, group in fixed.groups.items()}
        quality = audit_quality(original, score_masks, original, self.context.palette)
        baseline_png = self.output / "baseline.png"
        render_view(start, "isometric", baseline_png, self.context.palette)
        manifests = []
        resume = self.context.config.resume_checkpoint
        if resume:
            parent = (self.context.root / resume).resolve()
            data, memory, manifest = restore(parent, identity)
            manifests = resume_chain(parent, identity)
            manifest["path"] = str(parent)
        else:
            data = start
            parent, stage = checkpoint_stage(self.output, 0)
            self.save_reports(stage, memory, {}, [], [], [], quality, {}, {"number": 0, "changed": 0, "score": quality["score"]})
            render_view(start, "isometric", stage / "isometric.png", self.context.palette)
            render_view(start, "front", stage / "front.png", self.context.palette)
            memory["states"].append(content_hash(original))
            manifest = commit_checkpoint(stage, parent, start, memory, {"status": "initial", "number": 0, "identity": identity,
                                         "parent_sha256": None, "input_sha256": identity["initial_sha256"],
                                         "score": quality["score"], "path": str(parent)}, source=start_file)
            manifests.append(manifest)
        write_json(self.output / "run_manifest.json", {"identity": identity, "perception": str(archived),
                   "iteration_ceiling": ceiling, "reused_perception": True, "resume": str(resume) if resume else None})
        reason = None
        for number in range(manifest["number"] + 1, ceiling + 1):
            keys = select(memory, limit=self.opts["tasks_per_iteration"])
            if not keys:
                reason = "no_remaining_feasible_tasks"
                break
            folder, stage = checkpoint_stage(self.output, number)
            try:
                data, memory, manifest = self.iterate(number, folder, stage, data, memory, manifest, policy, keys,
                                                       original, score_masks, identity, baseline_png)
            except ValueError as error:
                if "ceiling" not in str(error) and "budget" not in str(error):
                    raise
                write_json(stage / "interruption.json", {"reason": str(error), "retained_checkpoint": str(parent)})
                reason = "budget_exhausted"
                break
            parent = folder
            manifests.append(manifest)
            reason = stop_reason(memory, number, ceiling, early=self.context.config.early_stopping)
            print(f"V5 iteration {number}: {manifest['status']}, score {manifest['score']}", flush=True)
            if reason:
                break
        best = max(manifests, key=lambda row: (row["score"], -row["number"]))
        output = self.output
        for filename, item in (("best_checkpoint.json", best), ("final_checkpoint.json", manifest),
                               ("stopping_report.json", {"reason": reason or "iteration_ceiling",
                                 "latest_iteration": manifest["number"], "selected_iteration": best["number"],
                                 "reached": [m["number"] for m in manifests],
                                 "not_reached": sorted({1, 3, 5, 10} - {m["number"] for m in manifests})})):
            write_json(output / filename, item)
        metrics = [load_json(Path(m["path"]) / "iteration_metrics.json") for m in manifests]
        write_json(output / "iteration_metrics.json", metrics)
        with (output / "iteration_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            columns = sorted(set().union(*(row.keys() for row in metrics)))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(metrics)
        best_data, best_memory, _ = restore(Path(best["path"]), identity)
        final = output / "final"
        final.mkdir()
        for name in ("block_data.npz", "building.schem"):
            copyfile(Path(best["path"]) / name, final / name)
        self.editor = self.assemble(best_data, policy).editor
        validation = functional_report(self.editor.blocks)
        return ExperimentResult(final=best_data, actions=best_memory["actions"], model_usage=self.decision.usage(),
                                validation={"agent": {"valid": validation["valid"], "functional_blocks": validation,
                                    "interior": self.editor.inside.report(), "navigation": self._navigate(),
                                    "exterior_preservation_proxy": self.editor.diff()["exterior_preservation"],
                                    "selected_checkpoint": best["number"]}})

    def iterate(self, number, folder, stage, data, memory, parent, policy, keys, original, score_masks, identity, baseline):
        started = perf_counter()
        before_cost = self.decision.usage()
        assembly = self.assemble(data, policy)
        current = assembly.editor.initial
        self.editor = assembly.editor
        observer, observations, payload, paths, requested = self.observation(
            number, stage, data, parent["output_sha256"], assembly, keys, memory)
        evidence, occ_hash, sam_seconds = self.grounding(number, stage, observer, observations, payload, paths, assembly, memory)
        grounded, protected = self.make_regions(assembly, current, parent["output_sha256"], occ_hash, evidence, memory)
        tx = Transactions(current, protected, self.limits)
        options = {key: {"instance_id": key, "grounding_id": region["source"], "basis": region["basis"],
                         "editable_cells": len(region["accepted"]),
                         "current_materials": tx.material_histogram(region["accepted"]),
                         "candidate_materials": material_candidates(memory["semantic"][key], self.context.palette),
                         "reference_ids": memory["semantic"][key]["evidence_ids"],
                         "verified_opening": bool((region["opening"] or {}).get("verified"))}
                   for key, region in grounded.items()}
        ready = {key: row for key, row in options.items() if (row["editable_cells"] or row["verified_opening"])
                 and (not self.restrict_functional or memory["semantic"][key]["semantic_type"] not in OPENINGS)}
        proposed = self.ask(number, "component_planning", EditPlan, {
            "grounded": ready, "memory": retrieve(memory, list(ready)),
            "previous_critic": memory["evaluation"][-1].get("critic") if memory["evaluation"] else None,
        }, (self.reference, *paths[:3])) if ready else EditPlan(intents=[])
        self.apply(proposed, grounded, tx, memory, number)
        self.editor.blocks = tx.blocks
        navigation = self._navigate()
        envelope = self.editor.inside
        interior_cells = set() if self.restrict_functional else set(map(tuple, np.argwhere(envelope.removal).tolist()))
        interior = tx.hollow(interior_cells,
                             protected | set(map(tuple, np.argwhere(envelope.protected).tolist())),
                             navigation["entrances"], data.dimensions, policy.max_interior_removed)
        self.editor.blocks = tx.blocks
        draft = self.editor.snapshot()
        image = stage / "candidate.png"
        render_view(draft, "isometric", image, self.context.palette)
        changes = {p for p in current.keys() | tx.blocks.keys() if current.get(p) != tx.blocks.get(p)}
        evaluation = audit_quality(tx.blocks, score_masks, original, self.context.palette)
        fingerprint = content_hash(tx.blocks)
        regressed = (not evaluation["valid"] or changes - tx.mask or evaluation["score"] < parent["score"]
                     or self.fixed_geometry and current.keys() != tx.blocks.keys()
                     or bool(changes) and fingerprint in memory["states"])
        status = "rolled_back" if regressed else "accepted" if changes else "no_edit"
        if regressed:
            draft.save_npz(stage / "rejected_block_data.npz")
            write_json(stage / "rollback.json", {"attempted_sha256": sha256_file(stage / "rejected_block_data.npz"),
                       "target": parent["path"], "restored_sha256": parent["output_sha256"],
                       "oscillation": fingerprint in memory["states"], "quality_regression": evaluation["score"] < parent["score"]})
            accepted = data
            for row in tx.log:
                if row["status"] == "validated":
                    row["status"] = "iteration_rolled_back"
        else:
            accepted = draft if changes else data
            if changes:
                memory["states"].append(fingerprint)
        after_image = stage / "isometric.png"
        render_view(accepted, "isometric", after_image, self.context.palette)
        render_view(accepted, "front", stage / "front.png", self.context.palette)
        compact_actions = [{k: v for k, v in row.items() if k not in {"delta", "validation"}} for row in tx.log]
        critique = None
        # An iteration with no grounded action still records why no localization survived.
        if changes:
            try:
                critique = self.ask(number, "critic", Critic, {
                    "actual_actions": compact_actions, "quality": evaluation, "iteration_status": status,
                    "previous_checkpoint_sha256": parent["output_sha256"],
                }, (self.reference, image_input(baseline), image_input(Path(parent["path"]) / "isometric.png"),
                    image_input(after_image))).model_dump(mode="json")
            except RuntimeError as error:
                critique = {"status": "unavailable", "reason": str(error)}
        for key in keys:
            task = memory["tasks"][key]
            rows = [row for row in tx.log if row["instance_id"] == key]
            goal = next((row for row in rows if row["status"] == "validated"), None)
            role = memory["semantic"][key]["structural_role"]
            family = assembly.groups.get(role)
            complete = bool(goal) and (not family or len(grounded[key]["accepted"]) >= .80 * len(family.accepted))
            task["status"] = ("completed" if complete else "partially_completed" if goal else
                              "grounding_partial" if key in ready else "localization_failed")
            if goal:
                task["target"] = goal["material"]
                if complete and family:
                    for sibling, comp in memory["semantic"].items():
                        if sibling != key and sibling in memory["tasks"] and comp["structural_role"] == role:
                            memory["tasks"][sibling].update(status="completed", target=goal["material"], shared_scope=key)
            for row in rows:
                task["history"].append({k: v for k, v in row.items() if k not in {"delta", "validation"}})
                if row["status"] not in {"validated", "already_appropriate"}:
                    memory["failures"].append({"instance_id": key, "iteration": number, "reason": row["reason"]})
        memory["actions"].extend(tx.log)
        memory["evaluation"].append({"iteration": number, "quality": evaluation, "critic": critique, "status": status})
        new_grounding = any(r["sam"] or r["geometry"] or (r.get("opening") or {}).get("verified") for r in evidence.values())
        score = parent["score"] if regressed else evaluation["score"]
        memory["no_progress"] = 0 if score > parent["score"] or new_grounding else memory["no_progress"] + 1
        flat = {key: {k: xyz(v) if isinstance(v, set) else v for k, v in region.items() if k != "opening"}
                for key, region in grounded.items()}
        end_cost = self.decision.usage()
        usage = {k: (end_cost[k] or 0) - (before_cost[k] or 0) for k in
                 ("requests", "generation_requests", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd",
                  "campaign_accounted_usd")}
        actual = [delta for row in tx.log if row["status"] == "validated" for delta in row.get("delta", [])]
        stats = {"number": number, "score": score, "changed": len(actual), "status": status,
                 "selected_tasks": len(keys), "views": len({r[0]["view"] for r in observations.values()}),
                 "crops": len(observations), "grounded": len(ready),
                 "sam_attempts": sum(bool(r.get("sam_attempts")) for r in evidence.values()),
                 "sam_accepted": sum(r["sam_status"] == "sam_valid" for r in evidence.values()),
                 "sam_only_edits": sum(r.get("sam_only_edits", 0) for r in tx.log if r["status"] == "validated"),
                 "sam_cpu_seconds": sam_seconds, "seconds": round(perf_counter()-started, 3), **usage}
        self.save_reports(stage, memory, {"records": evidence, "fused": flat}, proposed.model_dump(mode="json"),
                          tx.log, actual, {**evaluation, "critic": critique, "interior_action": interior}, usage, stats)
        write_json(stage / "requested_views.json", requested.model_dump(mode="json"))
        write_json(stage / "validation_report.json", {"status": status, "valid": not regressed,
                   "outside_authorized": len(changes - tx.mask), "score": score, "navigation": navigation,
                   "interior": envelope.report(), "protected_material_writes": sum(
                       tuple(row["xyz"]) in protected for row in actual if row["before"] and row["after"])})
        checkpoint = commit_checkpoint(stage, folder, accepted, memory, {
            "identity": identity, "status": status, "number": number, "path": str(folder), "score": score,
            "parent_sha256": sha256_file(Path(parent["path"]) / "checkpoint.json"), "parent_path": parent["path"],
            "input_sha256": parent["output_sha256"],
        }, source=Path(parent["path"]) / "block_data.npz" if status != "accepted" else None)
        return accepted, memory, checkpoint

    @staticmethod
    def save_reports(stage, memory, grounding, proposed, actions, diff, evaluation, usage, stats):
        for name, content in (("component_registry", memory["semantic"]), ("task_registry", memory["tasks"]),
                              ("grounding_results", grounding), ("proposed_actions", proposed),
                              ("executed_actions", actions), ("actual_edit_diff", diff),
                              ("evaluation", evaluation), ("api_usage", usage), ("iteration_metrics", stats)):
            write_json(stage / f"{name}.json", content)
        write_json(stage / "validation_report.json", {"valid": evaluation["valid"], "status": stats.get("status", "initial")})
        if not (stage / "observation_index.json").is_file():
            write_json(stage / "observation_index.json", {})

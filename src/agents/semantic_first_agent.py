"""V4 experiment orchestration and paired semantic evidence."""

from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np

from scripts.prepare_sam_views import prepare
from src.agents.editing_v4 import Transactions
from src.agents.functional_agent import FunctionalAgent, LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.grounding.candidate_regions import surface_candidates
from src.agents.grounding.component_assembly import Assembly, bbox
from src.agents.grounding.semantic_v4 import (
    MobileSAM,
    RegisteredView,
    bmask,
    filter_mask,
    opening_hypothesis,
    pixel_prompt,
    read_binary,
    save_binary,
    save_grounding,
    surface,
)
from src.agents.semantic_v4 import (
    ONTOLOGY,
    Localizations,
    Perception,
    Plan,
    Review,
    material_candidates,
    registry,
)
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.budget import M22_PHASE
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult
from src.geometry.editing_preview import render_view
from src.minecraft.functional_blocks import functional_report


def archive_opening(opening):
    return {key: sorted(value) if isinstance(value, set) else value for key, value in opening.items()}


def adjudicate(independent, votes, geometry, role):
    if not independent or role not in {"main_wall", "raised_wall", "main_roof", "raised_roof", "foundation"}:
        return set()
    # Distinct cameras must corroborate any new occupied editable cell.
    return {p for p in independent - geometry if len(votes[p]) >= 2}


class SharedEvidence:
    def __init__(self, agent):
        self.agent = agent
        self.ctx = ctx = agent.context
        cache = Path(load_json(ctx.output_dir / "input_manifest.json")["cache_dir"])
        prompts = ctx.root / agent.opts["prompts"]
        self.identity = {"initial_sha256": sha256_file(cache / "block_data.npz"),
                         "reference_sha256": [sha256_file(p) for p in agent.references],
                         "model": ctx.model.model_id, "reasoning": ctx.model.reasoning_effort,
                         "schema_sha256": sha256_file(Path(__file__).with_name("semantic_v4.py")),
                         "request_prompt_sha256": {p: sha256_file(prompts / f"{p}.md")
                                                   for p in ("perception", "localization")}}
        self.previous = None
        self.focus_keys = set()
        if ctx.config.focus_run:
            prior = ctx.config.focus_run
            identity = load_json(prior / "shared_evidence.json")
            if (load_json(prior / "status.json")["status"] != "completed"
                    or any(identity.get(k) != value for k, value in self.identity.items())):
                raise ValueError("Targeted follow-up must use the same initial input, model and perception schema.")
            self.previous = Path(identity["folder"])
            self.focus_keys = {key for key, value in load_json(prior / "semantic_3d_registry.json").items()
                               if value["presence"] == "present" and value["structural_role"] in
                               {"main_wall", "main_roof", "raised_wall", "raised_roof"} and value["voxels"] < 30
                               and "overlapping_owner" not in value}
            if not self.focus_keys:
                raise ValueError("The prior run has no unresolved material surface to ground.")
            self.identity["targeted_from"] = {"run": prior.name, "instances": sorted(self.focus_keys)}
        parent = 'm22-generalization/shared_v4' if ctx.budget_phase == M22_PHASE else 'agent-v4/shared'
        self.folder = ctx.root / 'outputs/reports' / parent / object_hash(self.identity)[:24]
        self.initial_folder = cache

    def call(self, stage, payload, schema, images, budget):
        decision = self.agent.decision
        if self.ctx.budget_phase != M22_PHASE:
            decision.phase = "v4_terra" if self.ctx.model.profile_id == "gpt_b" else budget
        return decision.request(stage, self.agent._prompt(stage.split("_", 1)[0], payload), schema, images)

    def load(self):
        from fcntl import LOCK_EX, flock

        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / ".lock").open("ab") as lock:
            flock(lock, LOCK_EX)
            return self._obtain()

    def _obtain(self):
        folder = self.folder
        found = folder / "semantic_perception.json"
        views = folder / "registered"
        if not (views / "views.json").is_file():
            prepare(self.initial_folder, views)
        if load_json(views / "views.json")["initial_block_data_sha256"] != self.identity["initial_sha256"]:
            raise ValueError("Registered views have a different initial BlockData identity.")
        images = tuple(image_input(p) for p in self.agent.references)
        ref_ids = [f"reference_{i:02}" for i in range(1, len(images) + 1)]
        if self.previous and not found.is_file():
            for name in ("semantic_perception.json", "localization_architecture.json", "localization_details.json"):
                original = self.previous / name
                if original.is_file():
                    copyfile(original, folder / name)
            write_json(folder / "originating_run.json", {"reused": str(self.previous), "run": self.ctx.output_dir.name,
                                                         **self.identity})
        if found.is_file():
            perception = Perception.model_validate(load_json(found))
        else:
            perception = self.call("perception", {"ontology": ONTOLOGY, "reference_ids": ref_ids},
                                   Perception, images, "v4_perception")
            registry(perception, set(ref_ids))
            write_json(found, perception.model_dump(mode="json"))
            write_json(folder / "originating_run.json", {"run": self.ctx.output_dir.name, **self.identity})
        entries, tasks = registry(perception, set(ref_ids))
        write_json(folder / "component_registry.json", entries)
        write_json(folder / "localization_tasks.json", tasks)
        groups = {"architecture": [], "details": []}
        for task in tasks:
            subset = "architecture" if task["semantic_type"] in {"building", "wall", "roof", "tower", "spire", "dome"} else "details"
            groups[subset].append(task)
        observations, unresolved = [], set()
        for name, targets in groups.items():
            view_ids = ("front", "back", "left", "right", "isometric", "top") if name == "architecture" else (
                "front", "back", "left", "right", "isometric")
            if not targets:
                continue
            result_file = folder / f"localization_{name}.json"
            if result_file.is_file():
                result = Localizations.model_validate(load_json(result_file))
            else:
                rendered = tuple(image_input(views / "renders" / f"{view}.png") for view in view_ids)
                result = self.call(f"localization_{name}", {"tasks": targets, "registered_views_in_order": view_ids},
                                   Localizations, (*images[:1], *rendered), "v4_localization")
                write_json(result_file, result.model_dump(mode="json"))
            subset_keys = {task["instance_id"] for task in targets}
            observations.extend(row for row in result.observations if row.instance_id in subset_keys and row.view in view_ids)
            unresolved.update(result.unresolved)
        if self.focus_keys:
            targets = [task for task in tasks if task["instance_id"] in self.focus_keys]
            without_front = ("back", "isometric", "left", "right")
            filename = folder / "localization_focus.json"
            if filename.is_file():
                result = Localizations.model_validate(load_json(filename))
            else:
                focus_images = tuple(image_input(views / "renders" / f"{view}.png") for view in without_front)
                result = self.call("localization_focus", {
                    "tasks": targets, "registered_views_in_order": without_front,
                    "follow_up": "Previous front-only localization missed these surfaces. Use a complementary registered view. "
                                 "Aim at the broad visual surface and exclude the foundation, openings, roof edges and sky.",
                }, Localizations, (*images[:1], *focus_images), "v4_verification")
                write_json(filename, result.model_dump(mode="json"))
            observations.extend(x for x in result.observations if x.instance_id in self.focus_keys and x.view in without_front)
        prompts = defaultdict(dict)
        boxes = {}
        rejected = []
        for i, loc in enumerate(observations, 1):
            key = f"p{i:03}"
            view = RegisteredView.load(views, loc.view)
            if loc.confidence == "low":
                rejected.append({"id": key, "instance_id": loc.instance_id, "reason": "low_localization_confidence"})
                continue
            try:
                prompt = pixel_prompt(loc.box, loc.positive, loc.negative, view.pixels.shape[::-1])
            except ValueError as error:
                rejected.append({"id": key, "instance_id": loc.instance_id, "reason": str(error)})
                continue
            prompts[loc.view][key] = prompt
            boxes[key] = {"localization": loc.model_dump(mode="json"), "prompt": prompt}
        write_json(folder / "localization_results.json", {"observations": [x.model_dump(mode="json") for x in observations],
                                                         "unresolved": sorted(unresolved), "rejected": rejected})
        write_json(folder / "sam_prompt_manifest.json", boxes)
        if self.ctx.budget_phase == M22_PHASE:
            return perception, entries, tasks, boxes, {"masks": [], "reason": "M-22 Boxes-only condition"}
        sam_file = views / "segmentation.json"
        if not sam_file.is_file() and (views / "masks").exists():
            (views / "masks").rename(views / f"failed_masks_{len(list(views.glob('failed_masks_*')))}")
        if not sam_file.is_file():
            MobileSAM(self.agent.opts["sam_revision"]).segment(views, dict(prompts))
        if not sam_file.is_file():
            raise ValueError("No valid semantic localization prompts were available for MobileSAM.")
        return perception, entries, tasks, boxes, load_json(sam_file)


class SemanticFirstAgent(FunctionalAgent):
    def __init__(self, context):
        super().__init__(context, regions={})
        self.decision = None
        self.sam = context.config.method == "llm_sam"

    def grounding(self, shared, entries, boxes, sam):
        runs = {}
        segmentation = {row["label"]: row for row in sam["masks"]}
        occupied = self.editor.initial
        seeds, box_seeds = defaultdict(set), defaultdict(set)
        votes = defaultdict(lambda: defaultdict(set))
        openings = {}
        for label, meta in boxes.items():
            loc, prompt = meta["localization"], meta["prompt"]
            key, name = loc["instance_id"], loc["view"]
            ent = entries[key]
            is_opening = ent["semantic_type"] in {"window", "door"}
            view = RegisteredView.load(shared / "registered", name)
            loose = bmask(view.pixels.shape, prompt["box"])
            box_cells = surface(view, loose, occupied, ent["structural_role"])
            box_seeds[key].update(box_cells)
            row = segmentation.get(label)
            accepted, reason, artifact = None, None, None
            if row is not None:
                ctx = shared / "registered"
                for field, relative in (("image", f"renders/{name}.png"), ("visibility", f"renders/{name}.pixels.npz"),
                                        ("camera", f"cameras/{name}.projection.json"), ("mask", row["mask"])):
                    if sha256_file(ctx / relative) != row[f"{field}_sha256"]:
                        raise ValueError(f"Stale registered segmentation {label}: {field}")
                variants = [{"path": row["mask"], "sha256": row["mask_sha256"]}, *row.get("alternatives", [])]
                for variant in variants:
                    if sha256_file(ctx / variant["path"]) != variant["sha256"]:
                        raise ValueError("Raw SAM variant checksum mismatch.")
                    raw = read_binary(ctx / variant["path"])
                    accepted, reason = filter_mask(raw, view, prompt, is_opening)
                    if accepted is not None:
                        artifact = variant["path"]
                        break
            elif self.context.budget_phase != M22_PHASE:
                raise ValueError(f"Missing registered segmentation {label}.")
            support = surface(view, accepted, occupied, ent["structural_role"]) if accepted is not None else set()
            if accepted is not None:
                save_binary(self.output / f"{label}_accepted.png", accepted)
                seeds[key].update(support)
                for voxel in support:
                    votes[key][voxel].add(name)
            if is_opening and (accepted is not None or not self.sam):
                mask = accepted if self.sam else loose
                candidate = opening_hypothesis(view, mask, prompt, occupied, ent["semantic_type"])
                candidate["view"] = name
                old = openings.get(key, {})
                if not old or (not old.get("verified") and candidate.get("verified")):
                    openings[key] = candidate
            runs[label] = {"instance_id": key, "view": name, "raw_mask": (row or {}).get("mask"),
                           "raw_overlay": (row or {}).get("overlay"),
                           "accepted": accepted is not None, "rejection": reason, "accepted_raw_variant": artifact,
                           "accepted_mask": f"{label}_accepted.png" if accepted is not None else None,
                           "visible_voxels": len(support), "box_voxels": len(box_cells)}
        if self.context.budget_phase == M22_PHASE:
            if not any(item["box_voxels"] for item in runs.values()):
                raise ValueError("Grounding gate failed: no registered boxes with visible semantic coordinates.")
        elif not any(item["accepted"] and item["visible_voxels"] for item in runs.values()):
            raise ValueError("Grounding gate failed: no validated visible semantic SAM masks.")
        protected = self.assembly.protected_openings | set().union(*(o["frame"] for o in openings.values()))
        occupied_masks, provenance, grounding = {}, {}, {}
        for key, entry in entries.items():
            role = entry["structural_role"]
            group = self.assembly.groups.get(role)
            geometry = group.accepted if group else set()
            box_support = box_seeds[key]
            sam_support = seeds[key]
            independent = sam_support - geometry
            accepted_only = adjudicate(independent, votes[key], geometry, role)
            direct = sam_support if self.sam else box_support
            overlap = geometry & direct
            # A registered seed validates ownership before completing an existing coherent V3 surface.
            extended = geometry if len(overlap) >= max(12, round(len(geometry) * .027)) else set()
            actionable = (extended | (overlap if group else set()) | (accepted_only if self.sam else set())) - protected
            if role == "foundation" and not group:
                actionable &= {p for p in direct if p[1] <= 2}
            occupied_masks[key] = actionable
            provenance[key] = {"direct": direct, "sam_only": accepted_only - protected,
                               "corroborated": {p for p, names in votes[key].items() if len(names) >= 2},
                               "agreement": sam_support & geometry, "potential_sam_only": independent,
                               "geometry_only": geometry - sam_support, "inferred": extended - direct}
            grounding[key] = {"views": sorted({p["view"] for p in runs.values() if p["instance_id"] == key and
                                                 (p["accepted"] if self.sam else p["box_voxels"])}),
                              "bbox": bbox(actionable or direct), "voxels": len(actionable),
                              "direct_voxels": len(direct), "opening": archive_opening(openings[key]) if key in openings else None,
                              "provenance": {k: len(v) for k, v in provenance[key].items()}}
        owners = {}
        for key, region in sorted(occupied_masks.items(), key=lambda row: (-grounding[row[0]]["direct_voxels"], row[0])):
            role = entries[key]["structural_role"]
            if region and role in owners and len(owners[role][1] & region) > .65 * len(region):
                grounding[key]["overlapping_owner"] = owners[role][0]
                region.difference_update(owners[role][1])
            elif region:
                owners.setdefault(role, (key, region))
        claims = Counter(p for mask in occupied_masks.values() for p in mask)
        conflicts = {p for p, number in claims.items() if number > 1}
        for key, mask in occupied_masks.items():
            ground = grounding[key]
            ground["conflicts"] = len(mask & conflicts)
            mask.difference_update(conflicts)
            ground["voxels"] = len(mask)
        write_json(self.output / "sam_mask_manifest.json", {"inference": sam, "decisions": runs,
                                                            "conditioning": "enabled" if self.sam else "ablation_diagnostic_only"})
        details = {f"{key}_{kind}": cells for key, sources in provenance.items() for kind, cells in sources.items()}
        save_grounding(self.output, grounding, {**occupied_masks, **details, "protected": protected, "conflicts": conflicts},
                       {key: value["cells"] for key, value in openings.items()})
        return occupied_masks, openings, provenance, grounding, protected | conflicts

    def apply(self, intents, entries, masks, openings, editor):
        for intent in intents:
            key, op, target = intent.instance_id, intent.operation, intent.material
            item = entries.get(key)
            if not item or not set(intent.evidence_ids) & set(item["evidence_ids"]):
                editor.log.append({"instance_id": key, "operation": op, "status": "rejected",
                                   "reason": "missing_structured_reference_evidence", "changed": 0})
            elif op == "material_replacement" and target in material_candidates(item, self.context.palette):
                role = "roof" if item["structural_role"].endswith("roof") else "wall"
                editor.material(key, target, masks[key], role)
            elif op == "functional_block_replacement" and self.context.budget_phase != M22_PHASE:
                editor.functional(key, item["semantic_type"], target, openings.get(key))
            elif op == "structural_shape_refinement" and item["structural_role"].endswith("roof"):
                editor.structural(key, target, masks[key])
            else:
                editor.log.append({"instance_id": key, "operation": op, "changed": 0,
                                   "status": "already_appropriate" if op == "retain" else "unresolved" if op == "defer" else "rejected",
                                   "reason": intent.reason if op in {"retain", "defer"} else "material_or_shape_not_supported"})

    def run(self):
        if not self.references:
            raise ValueError("V4 requires real publisher reference evidence.")
        policy = EditPolicy.model_validate({**read_yaml(self.context.root / self.opts["policy"]),
                                            "max_output_tokens": self.opts["output_token_ceiling"]})
        self.decision = LiveDecision(self.context, policy, self.output)
        shared = SharedEvidence(self)
        perception, entries, tasks, boxes, sam = shared.load()
        self.editor.regions = surface_candidates(self.context.initial, self.context.palette, self.editor.inside)
        self.assembly = Assembly(self.editor)
        for name in ("semantic_perception.json", "component_registry.json", "localization_tasks.json",
                     "localization_results.json", "sam_prompt_manifest.json", "originating_run.json"):
            copyfile(shared.folder / name, self.output / name)
        write_json(self.output / "shared_evidence.json", {"folder": str(shared.folder), **shared.identity})
        write_json(self.output / "ontology_results.json", {o.category: o.presence for o in perception.components})
        masks, openings, provenance, ground, protected = self.grounding(shared.folder, entries, boxes, sam)
        assessment = {key: {**entry, **ground[key], "material_candidates": material_candidates(entry, self.context.palette)}
                      for key, entry in entries.items()}
        for item in assessment.values():
            if item["opening"]:
                item["opening"] = {k: v for k, v in item["opening"].items() if k not in
                                   {"cells", "frame", "supports", "occupied_on_plane"}}
        if self.context.budget_phase != M22_PHASE:
            self.decision.phase = "v4_terra" if self.context.model.profile_id == "gpt_b" else "v4_editing"
        self.decision.max_tokens = min(self.decision.max_tokens, 3500)
        initial = shared.folder / "registered/renders"
        images = tuple(image_input(path) for path in self.references[:1])
        compact = {key: {k: item[k] for k in ("name", "semantic_type", "appearance", "structural_role",
                                              "voxels", "material_candidates", "opening")}
                   for key, item in assessment.items()}
        plan = self.decision.request("component_planning", self._prompt("component_planning", {
            "instances": compact, "publisher_id": "reference_01",
        }), Plan, (*images, image_input(initial / "isometric.png")))
        limits = read_yaml(self.context.root / self.opts["component_policy"])
        transactions = Transactions(self.editor.initial, protected, limits)
        self.apply(plan.intents, entries, masks, openings, transactions)
        self.editor.blocks = transactions.blocks
        final = self._snapshot(self.output / "after_initial_edit", all_views=True)
        if self.context.budget_phase != M22_PHASE:
            self.decision.phase = "v4_terra" if self.context.model.profile_id == "gpt_b" else "v4_verification"
        review = self.decision.request("critic", self._prompt("critic", {
            "reference_evidence_id": "reference_01",
            "instances": compact, "actual_commits": [{k: v for k, v in row.items() if k != "delta"}
                                                      for row in transactions.log],
            "navigation": self._navigate(),
        }), Review, (*images, image_input(final["isometric"]), image_input(final["back"])))
        self.apply(review.refinements, entries, masks, openings, transactions)
        self.editor.blocks = transactions.blocks
        navigation = self._navigate()
        envelope = self.editor.inside
        candidates = set() if self.context.budget_phase == M22_PHASE else set(map(tuple, np.argwhere(envelope.removal).tolist()))
        removed = transactions.hollow(candidates,
                                      set(map(tuple, np.argwhere(envelope.protected).tolist())),
                                      navigation["entrances"], self.context.initial.dimensions,
                                      policy.max_interior_removed)
        self.editor.blocks = transactions.blocks
        result = self.editor.snapshot()
        navigation = self._navigate()
        inside = envelope.report()
        inside.update(removed_internal_blocks=removed["removed"], decision=removed["reason"],
                      grounded_protected_voxels=len(protected))
        actions = transactions.log
        for key, entry in assessment.items():
            attempts = [a for a in actions if a["instance_id"] == key]
            entry["completion"] = next((a["status"] for a in reversed(attempts) if a["status"] == "validated"),
                                       attempts[-1]["status"] if attempts else "unresolved")
            entry["reason"] = attempts[-1]["reason"] if attempts else (
                "no_validated_localization" if not ground[key]["views"] else "no_approved_edit_intent")
            entry["actual_sam_only_edits"] = sum(tuple(delta["xyz"]) in provenance[key]["sam_only"]
                                               for a in attempts for delta in a.get("delta", [])) if self.sam else 0
            entry["final_materials"] = transactions.material_histogram(masks[key])
            entry["opening"] = archive_opening(openings[key]) if key in openings else None
        for name, json_value in {
            "global_edit_plan": plan.model_dump(mode="json"), "critic": review.model_dump(mode="json"),
            "material_plan": [i.model_dump(mode="json") for i in plan.intents if i.operation == "material_replacement"],
            "functional_plan": [i.model_dump(mode="json") for i in plan.intents
                                if i.operation in {"functional_block_replacement", "structural_shape_refinement"}],
            "actual_edit_diff": [p for a in actions for p in a.get("delta", [])],
            "semantic_3d_registry": assessment, "component_completion": assessment,
            "interior_report": inside, "navigation_report": navigation,
        }.items():
            write_json(self.output / f"{name}.json", json_value)
        validation = functional_report(transactions.blocks)
        affected = {p for p in transactions.blocks.keys() | self.editor.initial.keys()
                    if transactions.blocks.get(p) != self.editor.initial.get(p)}
        outside = len(affected - transactions.mask)
        render_view(result, "isometric", self.output / "final_isometric.png", self.colors)
        return ExperimentResult(final=result, actions=actions, model_usage=self.decision.usage(), validation={"agent": {
            "valid": validation["valid"] and outside == 0, "functional_blocks": validation,
            "navigation": navigation, "interior": inside,
            "exterior_preservation_proxy": self.editor.diff()["exterior_preservation"],
            "protected_material_violations": sum(tuple(p["xyz"]) in protected for a in actions
                                                 if a["operation"] == "material_replacement" for p in a.get("delta", [])),
            "out_of_mask_changes": outside,
            "mask_iou": None,
            "paired_evidence": shared.identity, "semantic_tasks": len(tasks),
        }})

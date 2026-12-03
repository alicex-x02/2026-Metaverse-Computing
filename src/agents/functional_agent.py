"""Single-agent semantic and functional editing for the experiment Method."""

import base64
import io
import json
import shutil
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from src.agents.functional_tools import Command, EditPolicy, FunctionalEditor, Patch
from src.agents.grounding.geometry_provider import cells, geometry_candidates, ground
from src.agents.observation.gaussian_query import GaussianQuery
from src.agents.openai_client import (
    AgentSettings,
    GenerationBudget,
    OpenAIClient,
    load_settings,
)
from src.agents.semantic_editing import (
    Alignment,
    SemanticSummary,
    Structured,
    mock_summary,
    validate_observation_evidence,
)
from src.experiments.artifacts import write_json
from src.experiments.budget import MODELS, BudgetLedger
from src.experiments.registry import read_yaml
from src.experiments.schemas import ExperimentResult, MethodContext
from src.geometry.block_observation import BlockGeometry, bounding_box
from src.geometry.editing_preview import VIEWS, montage, render_sections, render_view
from src.minecraft.block_data import BlockData, read_schematic, write_schematic
from src.minecraft.functional_blocks import (
    DIRECTIONS,
    functional_report,
    kind,
    shift,
    validate_door,
)
from src.minecraft.interior import navigation
from src.minecraft.mock_world import MockWorld

STAGES = {"appearance": "01_appearance", "structure": "02_structure", "functional": "03_functional",
          "hollowing": "04_hollowing"}
COMPARE_VIEWS = ("front", "right", "top", "isometric")


class Step(Structured):
    stage: Literal["appearance", "structure", "functional", "hollowing"]
    command: Command


class Plan(Structured):
    alignments: list[Alignment] = Field(max_length=30)
    steps: list[Step] = Field(max_length=24)


class Critique(Structured):
    verdict: Literal["accept", "refine", "rollback", "stop"]
    observations: list[str] = Field(max_length=8)
    steps: list[Step] = Field(max_length=8)


def image_input(path: Path) -> str:
    stream = io.BytesIO()
    with Image.open(path) as picture:
        picture.thumbnail((800, 800))
        picture.convert("RGB").save(stream, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def json_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def normalize_evidence(summary: SemanticSummary, supplied: set[str]) -> list[dict]:
    """Downgrade unsupported citations while retaining the raw response separately."""
    observations = [summary.building_type, summary.building_function, summary.architectural_style,
                    summary.overall_shape, *summary.material_palette, *summary.color_palette,
                    *summary.spatial_relationships, *(c.evidence for c in summary.semantic_components)]
    corrections = []
    summary.supporting_image_ids = [image for image in summary.supporting_image_ids if image in supplied]
    for item in observations:
        invalid = set(item.image_ids) - supplied
        if invalid or (item.status == "observed" and not item.image_ids):
            corrections.append({"description": item.description, "invalid_ids": sorted(invalid),
                                "previous_status": item.status})
            item.image_ids = [image for image in item.image_ids if image in supplied]
            item.status = "unknown" if not item.image_ids else "inferred"
            if not item.image_ids:
                item.confidence = 0
    validate_observation_evidence(summary, supplied)
    return corrections


class LiveDecision:
    """Reserve an upper bound before each no-retry token count/generation pair."""

    def __init__(self, context: MethodContext, policy: EditPolicy, output: Path):
        profile = context.model
        if not context.live_opt_in or not profile or profile.availability_status != "verified" or not profile.model_id:
            raise ValueError("Live execution requires explicit opt-in and a verified model profile.")
        if not {"image_input", "structured_outputs"} <= set(profile.supported_features):
            raise ValueError("Selected profile lacks declared multimodal Structured Outputs support.")
        settings = load_settings(context.root)
        settings.agents["functional_editing"] = AgentSettings(model=profile.model_id,
                                                            reasoning_effort=profile.reasoning_effort)
        self.price = settings.prices.get(profile.model_id)
        if self.price is None or profile.model_id not in MODELS:
            raise ValueError("Live execution requires an approved pilot model with a configured price.")
        self.policy, self.profile = policy, profile
        self.max_tokens = min(policy.max_output_tokens, profile.max_output_tokens)
        self.log = output / "api_usage.jsonl"
        self.client = OpenAIClient(settings, self.log)
        self.reserved = 0.0
        self.calls = []
        self.ledger = BudgetLedger(context.root / "outputs/budget" / context.campaign_id)
        self.phase, self.run_id = context.budget_phase, context.output_dir.name
        self.responses = context.output_dir / "live_responses"

    def _rows(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.is_file() else []

    def request(self, phase: str, prompt: str, schema, images: tuple[str, ...]):
        budget = GenerationBudget(self.policy.max_input_tokens, self.profile.api_budget_usd - self.reserved)
        reserve = budget.estimate(self.price, budget.max_input_tokens, self.max_tokens)
        if 2 * (len(self.calls) + 1) > self.policy.max_requests or self.reserved + reserve > self.profile.api_budget_usd:
            raise ValueError("API request or estimated cost ceiling reached before sending.")
        token = self.ledger.reserve(amount=reserve, phase=self.phase, operation=phase,
                                    model=self.profile.model_id, run=self.run_id)
        self.reserved += reserve
        offset = len(self._rows())
        started = perf_counter()
        call = {"phase": phase, "reserved_upper_usd": reserve, "status": "error"}
        self.calls.append(call)
        try:
            value = self.client.generate("functional_editing", prompt, schema=schema, image_urls=images,
                                         max_output_tokens=self.max_tokens, budget=budget, image_detail="low")
        except Exception as error:  # noqa: BLE001 - Keep SDK bodies and image payloads out of logs.
            raise RuntimeError(f"Live {phase} failed ({type(error).__name__}).") from None
        finally:
            call["seconds"] = round(perf_counter() - started, 6)
            rows = self._rows()[offset:]
            observed = next((r["estimated_cost_usd"] for r in rows if r["endpoint"] == "responses"), None)
            counted = next((r["input_tokens"] for r in rows if r["endpoint"] == "responses.input_tokens.count"), None)
            actual = None
            if observed is not None and counted is not None:
                actual = 1.1 * (observed + counted * max(self.price.input, self.price.cache_write) / 1_000_000)
                self.reserved += actual - reserve
            self.ledger.settle(token, amount=actual, generation=observed, rows=rows)
        call["status"] = "completed"
        self.responses.mkdir(exist_ok=True)
        write_json(self.responses / f"{len(self.calls):02}_{phase}.json", value.model_dump(mode="json"))
        return value

    def usage(self) -> dict:
        rows = self._rows()
        generation = [row for row in rows if row["endpoint"] == "responses"]
        estimates = [row["estimated_cost_usd"] for row in generation]
        counts = {}
        for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
            values = [row.get(key) for row in generation]
            counts[key] = sum(values) if values and all(value is not None for value in values) else None
        return {"model_id": self.profile.model_id, "reasoning_effort": self.profile.reasoning_effort,
                "requests": len(rows), "generation_requests": len(generation), "retry_count": 0,
                **counts, "cost_usd": sum(estimates) if estimates and all(v is not None for v in estimates) else None,
                "cost_basis": "published rates estimate, not invoice; token counting reserved in the upper bound",
                "campaign_accounted_usd": self.reserved, "calls": self.calls}


class FunctionalAgent:
    def __init__(self, context: MethodContext, *, regions=None, demonstration=None, mock_perception=None,
                 mock_feedback=None):
        self.context = context
        self.opts = read_yaml(context.root / context.config.semantic_agent)
        policy = EditPolicy.model_validate(read_yaml(context.root / self.opts["policy"]))
        if context.model:
            policy.max_tool_calls = min(policy.max_tool_calls, context.model.max_tool_calls)
            policy.max_feedback_iterations = min(policy.max_feedback_iterations, context.model.max_iterations)
        candidates = regions if regions is not None else geometry_candidates(context.initial)
        for region in context.grounded_regions:
            candidates[region.region_id] = Patch(
                cells(region.voxel_coordinates), region.label, region.label, registered_mask=region.evidence,
            )
        self.editor = FunctionalEditor(context.initial, candidates, policy, self.opts["materials"],
                                       read_yaml(context.root / self.opts["tools"]))
        self.query = GaussianQuery(context.input_ply, context.coordinate_transform, context.initial.dimensions,
                                   context.voxel_correspondence)
        self.demonstration, self.mock_perception = demonstration, mock_perception
        self.mock_feedback = mock_feedback or []
        self.output = context.working_input.parent / "agent"
        self.output.mkdir()
        self.colors = {**context.palette, "minecraft:oak_door": [128, 94, 55],
                       "minecraft:glass_pane": [174, 203, 210], "minecraft:stone_brick_stairs": [119, 117, 115]}
        self.references = tuple(path for path in context.reference_images if path.is_file())[:self.opts["max_reference_images"]]
        self.observation_views = []
        self.tool_results = []
        self.critics = []
        self.feedback_count = 0
        self.halt = None

    def _prompt(self, name: str, payload: dict) -> str:
        return ((self.context.root / self.opts["prompts"] / f"{name}.md").read_text(encoding="utf-8")
                + "\n" + json.dumps(payload, ensure_ascii=False))

    def _snapshot(self, directory: Path, *, all_views: bool = False) -> dict[str, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        data = self.editor.snapshot()
        data.save_npz(directory / "block_data.npz")
        write_schematic(data, directory / "building.schem")
        if data.to_mock_world().blocks != read_schematic(directory / "building.schem").to_mock_world().blocks:
            raise ValueError("Stage schematic failed its block-state roundtrip.")
        paths = {}
        for view in VIEWS if all_views else COMPARE_VIEWS:
            paths[view] = directory / f"{view}.png"
            render_view(data, view, paths[view], self.colors)
        return paths

    def _observation(self, command: Command) -> dict:
        editor = self.editor
        if command.tool == "query_gaussians":
            return self.query.query(editor.regions[command.region_id].cells)
        target = self.output / "observations"
        target.mkdir(exist_ok=True)
        path = target / f"query_{len(editor.trace):03}.png"
        if command.tool == "get_cross_section":
            if command.axis is None or command.layer is None:
                raise ValueError("Specify section axis and layer.")
            layer = BlockGeometry(editor.snapshot()).section(command.axis, command.layer)
            Image.fromarray(np.where(layer, 35, 237).astype("uint8")).resize((256, 256), Image.Resampling.NEAREST).save(path)
            self.observation_views.append(path)
            return {"axis": command.axis, "layer": command.layer, "occupied": int(layer.sum()), "image": path.name}
        if command.tool not in {"get_preview", "get_region_preview"}:
            raise ValueError("Unsupported observation.")
        mask = None
        if command.tool == "get_region_preview":
            mask = {command.region_id: np.asarray(sorted(editor.regions[command.region_id].cells), dtype=int)}
        render_view(editor.snapshot(), command.view or "isometric", path, self.colors, masks=mask)
        self.observation_views.append(path)
        return {"image": path.name}

    def _steps(self, stage: str, steps: list[Step]) -> None:
        for step in steps:
            if step.stage != stage:
                continue
            if len(self.editor.trace) >= self.editor.policy.max_tool_calls:
                self.halt = "tool_call_limit"
                break
            result = self.editor.call(stage, step.command, self._observation)
            self.tool_results.append({"stage": stage, "command": step.command.model_dump(mode="json"), "result": result})

    def _navigate(self) -> dict:
        editor = self.editor
        entrances = []
        core, bounds = editor.inside.core, editor.data.dimensions
        for p, state in editor.blocks.items():
            if not kind(state).endswith("_door") or "half=lower" not in state or validate_door(editor.blocks, p):
                continue
            facing = next(direction for direction in DIRECTIONS if f"facing={direction}" in state)
            dx, _, dz = DIRECTIONS[facing]
            candidates = []
            for inward in (-1, 1):
                for distance in range(1, 6):
                    q = shift(p, (dx * distance * inward, 0, dz * distance * inward))
                    if all(0 <= pos < size for pos, size in zip(q, bounds, strict=True)) and core[q]:
                        candidates.append((shift(p, (-dx * inward, 0, -dz * inward)), q))
                        break
            if len(candidates) != 1:
                entrances.append({"door": p, "valid": True, "reachability": "unresolved_inside_outside"})
                continue
            start, end = candidates[0]
            checks = {mode: navigation(editor.blocks, bounds, start, end, open_wooden_doors=mode == "open")
                      for mode in ("closed", "open")}
            eligible = int(core[:, start[1], :].sum())
            for check in checks.values():
                visited = check.pop("visited_cells")
                check["reachable_interior_cells"] = sum(bool(core[tuple(cell)]) for cell in visited)
                floor_cells = sum(cell[1] == start[1] and bool(core[tuple(cell)]) for cell in visited)
                check["walkable_floor_coverage_proxy"] = floor_cells / max(1, eligible)
            entrances.append({"door": p, "valid": True, "start": start, "end": end, **checks})
        tested = [entry["open"] for entry in entrances if "open" in entry]
        reachability = [entry["reachable"] for entry in tested]
        reachable = True if True in reachability else None if not reachability or None in reachability else False
        return {"status": "offline_proxy" if tested else "not_measured", "entrances": entrances,
                "external_to_interior_reachable": reachable,
                "minecraft_in_game": "not_tested"}

    def run(self) -> ExperimentResult:
        ctx, out = self.context, self.output
        initial = self._snapshot(out / "initial", all_views=True)
        shutil.copyfile(initial["isometric"], out / "initial_preview.png")
        render_sections(ctx.initial, out / "before_cross_section.png", axis=2)
        file_info = [{"id": f"S{i+1}", "file": path.name,
                      "source_type": ctx.scene.metadata.get("reference_type", "reference_image")}
                     for i, path in enumerate(self.references)]
        observation = {"building": self.editor.geometry.summary(), "candidate_regions": self.editor.describe_regions(),
                       "reference_images": file_info, "voxel_views": list(initial),
                       "camera_registration": "unverified", "camera_metadata_present": bool(ctx.camera_metadata),
                       "interior": self.editor.inside.report(),
                       "height_map": "observation_maps.npz#height", "section_views": ["before_cross_section.png"]}
        overlay = out / "grounding_preview.png"
        visible = {key: np.asarray(sorted(patch.cells)) for key, patch in self.editor.regions.items()
                   if patch.kind not in {"isolated", "interior"}}
        render_view(ctx.initial, "isometric", overlay, self.colors, masks=dict(list(visible.items())[:20]))
        observation["grounding_overlay"] = {"file": overlay.name, "regions": list(visible)[:20]}
        coords = self.editor.geometry.occupied
        top = np.where(coords, np.arange(coords.shape[1])[None, :, None], -1).max(axis=1)
        np.savez_compressed(out / "observation_maps.npz", height=top, protected=self.editor.inside.protected,
                            proposed_removal=self.editor.inside.removal, interior=self.editor.inside.core)
        write_json(out / "environment_observation.json", observation)
        live = self.decision = LiveDecision(ctx, self.editor.policy, out) if ctx.config.mode == "live" else None
        source_images = tuple(image_input(path) for path in self.references) if live else ()
        images = source_images + tuple(image_input(path) for path in [*initial.values(), overlay]) if live else ()
        if live:
            semantic = live.request("perception", self._prompt("perception", observation), SemanticSummary, images)
            corrections = normalize_evidence(semantic, {row["id"] for row in file_info} | set(initial) | {"overlay"})
            write_json(out / "semantic_evidence_corrections.json", corrections)
            plan = live.request("planning", self._prompt("planning", {
                **observation, "semantic": semantic.model_dump(mode="json"), "tools_by_stage": self.editor.tools,
                "allowed_materials": self.editor.materials, "command_schema": Command.model_json_schema(),
            }), Plan, images)
        else:
            semantic = self.mock_perception or mock_summary([], None)[0]
            first_region = next((key for key, patch in self.editor.regions.items() if patch.kind == "roof"), None)
            queries = [Step(stage="appearance", command=Command(tool="query_gaussians", region_id=first_region))
                       ] if first_region else []
            plan = self.demonstration or Plan(alignments=[], steps=queries)
        self._save_grounding(semantic, plan, file_info, live is not None)
        stages = {"initial": initial}
        for stage, name in STAGES.items():
            self._steps(stage, plan.steps)
            target = out / "stages" / name
            stages[stage] = self._snapshot(target)
            diff = self.editor.diff()
            write_json(target / "stage_metrics.json", {k: len(v) if isinstance(v, list) else v for k, v in diff.items()})
            write_json(target / "stage_validation.json", functional_report(self.editor.blocks))
        self._feedback(live, source_images)
        return self._finish(live, stages)

    def _save_grounding(self, semantic, plan: Plan, file_info: list[dict], live: bool) -> None:
        out = self.output
        source_ids = {row["id"] for row in file_info}
        voxel_ids = set(VIEWS) | {"overlay"}
        components = {c.label: c for c in semantic.semantic_components if c.evidence.status != "unknown"
                      and set(c.evidence.image_ids) & source_ids
                      and set(c.evidence.image_ids) <= source_ids | voxel_ids}
        grounding = ground(self.editor.regions, plan.alignments, source_ids, set(components), voxel_ids)
        write_json(out / "semantic_perception.json", {"mode": "live" if live else self.context.config.mode,
                                                     **semantic.model_dump(mode="json")})
        write_json(out / "initial_plan.json", plan.model_dump(mode="json"))
        write_json(out / "grounding_results.json", grounding)
        masks = {key: np.asarray(sorted(p.cells), dtype=int) for key, p in self.editor.regions.items()}
        np.savez_compressed(out / "region_masks.npz", **masks)
        graph = []
        for key, patch in self.editor.regions.items():
            item = components.get(patch.label)
            graph.append({"component_id": key, "region_id": key, "semantic_label": patch.label,
                          "bbox": bounding_box(masks[key]), "mask": f"region_masks.npz#{key}", "parent": "building",
                          "spatial_relationships": [patch.kind], "observed_material": item.apparent_material if item else None,
                          "current_block_states": sorted({self.editor.blocks.get(p, "minecraft:air") for p in patch.cells}),
                          "candidate_materials": self.editor.materials.get(patch.label, []), "evidence": patch.evidence,
                          "confidence": patch.confidence, "observation_status": item.evidence.status if item else "unknown",
                          "editable": patch.confidence >= self.editor.policy.min_confidence,
                          "registration_status": ("registered_voxel_mask" if patch.registered_mask else
                                                  "geometry_inferred" if patch.evidence else "unresolved"),
                          **({"registered_mask": patch.registered_mask} if patch.registered_mask else {})})
        write_json(out / "semantic_scene_graph.json", {"building_type": semantic.building_type.description, "components": graph})
        self.semantic_counts = {"detected": len(semantic.semantic_components),
                                "grounded": sum(row["registration_status"] != "unresolved" for row in grounding),
                                "unresolved": sum(row["registration_status"] == "unresolved" for row in grounding)}

    def _feedback(self, live: LiveDecision | None, source_images: tuple[str, ...]) -> None:
        for i in range(self.editor.policy.max_feedback_iterations + 1):
            paths = self._snapshot(self.output / f"feedback_{i}")
            payload = {"iteration": i, "executed": self.editor.trace[-8:], "deterministic": functional_report(self.editor.blocks),
                       "observations": self.tool_results[-8:]}
            try:
                review = live.request("critic", self._prompt("critic", payload), Critique, source_images
                                      + tuple(image_input(p) for p in [paths["front"], paths["isometric"],
                                                                       *self.observation_views[-2:]])) if live else (
                    self.mock_feedback[i] if i < len(self.mock_feedback) else
                    Critique(verdict="accept", observations=["Deterministic offline demonstration."], steps=[]))
            except (ValueError, RuntimeError) as error:
                self.halt = str(error)
                break
            self.critics.append({**review.model_dump(mode="json"), "iteration": i})
            if review.verdict in {"stop", "accept"} or i == self.editor.policy.max_feedback_iterations:
                break
            self.feedback_count += 1
            if review.verdict == "rollback":
                self._steps("hollowing", [Step(stage="hollowing", command=Command(tool="rollback_last_edit"))])
            else:
                for stage in STAGES:
                    self._steps(stage, review.steps)

    def _finish(self, live: LiveDecision | None, stages: dict) -> ExperimentResult:
        editor, out = self.editor, self.output
        final = editor.snapshot()
        render_view(final, "isometric", out / "final_preview.png", self.colors)
        render_view(final, "front", out / "final_front.png", self.colors)
        render_sections(final, out / "after_cross_section.png", axis=2)
        montage([(f"{name} | {view}", views[view]) for view in COMPARE_VIEWS for name, views in stages.items()],
                out / "pipeline_comparison.png", 5, 325, 250)
        montage([("Before", out / "initial_preview.png"), ("After", out / "final_preview.png")],
                out / "before_after_comparison.png", 2, 550, 380)
        montage([("Before section", out / "before_cross_section.png"), ("After section", out / "after_cross_section.png")],
                out / "interior_comparison.png", 2, 440, 330)
        diff = editor.diff()
        functional = functional_report(editor.blocks)
        interior = editor.inside.report()
        remaining = sum(p in editor.blocks for p in map(tuple, np.argwhere(editor.inside.core)))
        interior.update(removed_interior_blocks=sum(bool(editor.inside.removal[p]) for p in diff["removed"]),
                        protected_exterior_removed=diff["protected_exterior_removed"],
                        hollowing_protected_removed=sum(bool(editor.inside.protected[p])
                                                       for p in editor.removals if p not in editor.blocks),
                        final_interior_empty_space_ratio=(1 - remaining / interior["estimated_interior_volume"])
                        if interior["estimated_interior_volume"] else None)
        navigation_report = self._navigate()
        self._detail_images(navigation_report)
        usage = live.usage() if live else {"requests": 0, "cost_usd": None, "mode": "mock"}
        validation = {"valid": functional["valid"], "functional_blocks": functional, "interior": interior,
                      "navigation": navigation_report, "minecraft_in_game": "not_tested",
                      "exterior_preservation_proxy": diff["exterior_preservation"],
                      "silhouette_iou_proxy": diff["silhouette_iou_proxy"]}
        applied = [action for action in editor.actions if action["result"]["status"] == "applied"]
        for name, value in {"edit_diff.json": diff, "functional_blocks_report.json": functional,
                            "interior_hollowing_report.json": interior, "navigation_report.json": navigation_report,
                            "semantic_agent_metrics.json": {
                                "tool_calls": len(editor.trace), "feedback_iterations": self.feedback_count,
                                "applied_actions": len(applied), "semantic_components": self.semantic_counts,
                                "successfully_edited_regions": len({action["result"]["affected_region"] for action in applied}),
                                "rollback_count": len(editor.rollbacks), "halt": self.halt, "model_usage": usage,
                                "registered_reference_accuracy": None,
                            }}.items():
            write_json(out / name, value)
        for name, rows in {"agent_trace": editor.trace, "tool_results": self.tool_results,
                           "critic_feedback": self.critics, "rollback_history": editor.rollbacks}.items():
            json_lines(out / f"{name}.jsonl", rows)
        return ExperimentResult(final=final, actions=editor.actions, model_usage=usage, validation={"agent": validation})

    def _detail_images(self, navigation_report: dict) -> None:
        editor, out = self.editor, self.output
        detail_folder = out / "details"
        detail_folder.mkdir()
        panels = []
        applied = {action["result"]["affected_region"] for action in editor.actions
                   if action["stage"] == "functional" and action["result"]["status"] == "applied"}
        states = []
        for key in sorted(applied):
            patch = editor.regions[key]
            points = np.asarray(sorted(patch.cells), dtype=int)
            low = tuple(map(int, np.maximum(points.min(axis=0) - 2, 0)))
            high = tuple(np.minimum(points.max(axis=0) + 3, editor.data.dimensions))
            dimensions = tuple(map(int, np.asarray(high) - low))
            for label, blocks in (("before", editor.initial), ("after", editor.blocks)):
                world = MockWorld()
                world.blocks = {q: state for q, state in blocks.items()
                                if all(a <= b < c for a, b, c in zip(low, q, high, strict=True))}
                if not world.blocks:
                    continue
                sliced = BlockData.from_mock_world(world, dimensions, low)
                path = detail_folder / f"{key}_{label}.png"
                render_view(sliced, "isometric", path, self.colors)
                panels.append((f"{patch.kind} {label} | cubic proxy", path))
            states.append({"region": key, "kind": patch.kind, "blocks": [
                {"xyz": p, "state": editor.blocks.get(p)} for p in sorted(patch.cells)]})
        if panels:
            montage(panels, out / "functional_details.png", 2, 440, 330)
        write_json(out / "functional_block_states.json", {"regions": states, "visualization": "cubic proxy"})
        occupancy = editor.inside.protected[:, editor.inside.floor_y:, :].any(axis=1).T
        removed = np.zeros(editor.data.dimensions, dtype=bool)
        for q in editor.diff()["removed"]:
            if editor.inside.removal[q]:
                removed[q] = True
        pixels = np.full((*occupancy.shape, 3), 245, dtype="uint8")
        pixels[occupancy] = [107, 124, 146]
        pixels[removed.any(axis=1).T] = [224, 162, 78]
        for data in navigation_report["entrances"]:
            for x, _, z in data.get("open", {}).get("path", []):
                pixels[z, x] = [41, 145, 101]
        image = Image.fromarray(pixels)
        scale = max(1, 480 // max(image.size))
        image = image.resize(tuple(x * scale for x in image.size), Image.Resampling.NEAREST)
        sheet = Image.new("RGB", (max(image.width, 440), image.height + 36), "white")
        sheet.paste(image, (0, 34))
        ImageDraw.Draw(sheet).text((5, 7), "Top view | Gray protected | Gold removed | Green navigation", fill="black")
        sheet.save(out / "protected_interior_navigation.png")

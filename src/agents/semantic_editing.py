"""Offline-first semantic editing stages and their shared data contracts."""

import base64
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.editing_tools import TOOLS, EditingTools
from src.agents.openai_client import GenerationBudget, OpenAIClient
from src.agents.semantic_perception import load_perception


class Structured(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Observation(Structured):
    description: str
    status: Literal["observed", "inferred", "unknown"]
    confidence: float = Field(ge=0, le=1)
    image_ids: list[str]


class Component(Structured):
    label: str
    shape: str
    apparent_material: str
    evidence: Observation


class SemanticSummary(Structured):
    building_type: Observation
    building_function: Observation
    architectural_style: Observation
    overall_shape: Observation
    material_palette: list[Observation]
    color_palette: list[Observation]
    semantic_components: list[Component]
    spatial_relationships: list[Observation]
    confidence: float = Field(ge=0, le=1)
    supporting_image_ids: list[str]


class Edit(Structured):
    target_region: str
    semantic_label: str
    intention: str
    evidence: list[str]
    block_id: str
    expected_effect: str
    modifies_geometry: bool
    confidence: float = Field(ge=0, le=1)
    priority: int = Field(ge=1, le=10)


class EditPlan(Structured):
    edits: list[Edit]


def unknown(description: str = "Unknown from supplied evidence") -> Observation:
    return Observation(description=description, status="unknown", confidence=0, image_ids=[])


def mock_summary(photos: list[dict], cached: Path | None) -> tuple[SemanticSummary, str]:
    ids = [photo["id"] for photo in photos]
    if cached is not None and cached.is_file() and ids:
        record = json.loads(cached.read_text(encoding="utf-8"))
        photo = next((photo for photo in photos if photo["sha256"] == record["sha256"]), None)
        if photo:
            verified = load_perception(cached, Path(photo["path"]))
            return SemanticSummary(
                building_type=unknown(), building_function=unknown(), architectural_style=unknown(),
                overall_shape=Observation(description=verified.result.summary, status="observed", confidence=0.8,
                                          image_ids=[photo["id"]]),
                material_palette=[Observation(description=part.apparent_material, status="inferred", confidence=0.45,
                                              image_ids=[photo["id"]]) for part in verified.result.parts],
                color_palette=[], semantic_components=[Component(
                    label=part.name, shape=part.shape, apparent_material=part.apparent_material,
                    evidence=Observation(description=part.visual_evidence, status="observed", confidence=0.8,
                                         image_ids=[photo["id"]]),
                ) for part in verified.result.parts],
                spatial_relationships=[unknown(text) for text in verified.result.uncertainties],
                confidence=0.6, supporting_image_ids=[photo["id"]],
            ), "cached_live_single_photo"
    return SemanticSummary(building_type=unknown(), building_function=unknown(), architectural_style=unknown(),
                           overall_shape=unknown("Mock supplies no photo observations."), material_palette=[],
                           color_palette=[], semantic_components=[], spatial_relationships=[], confidence=0,
                           supporting_image_ids=[]), "mock"


def live_summary(client: OpenAIClient, agent: str, photos: list[dict], budget: float,
                 cache_dir: Path) -> tuple[SemanticSummary, str]:
    ids = [photo["id"] for photo in photos]
    prompt = ("Analyze the visible subject in these reference photos for semantic architectural editing. "
              f"Images are in this exact ID order: {ids}. Cite image_ids from that list for every observation. "
              "Separate directly observed facts from inferred use, styles or materials. Mark unknown parts explicitly; "
              "describe relative spatial relationships without inventing coordinates. Avoid background structures.")
    key = hashlib.sha256(json.dumps([prompt, client.settings.resolve(agent), SemanticSummary.model_json_schema(),
                                    [photo["sha256"] for photo in photos]], sort_keys=True).encode()).hexdigest()
    cached = cache_dir / f"{key}.json"
    if cached.is_file():
        return SemanticSummary.model_validate_json(cached.read_text(encoding="utf-8")), "cached_live_multiview"
    images = tuple("data:image/jpeg;base64," + base64.b64encode(Path(p["path"]).read_bytes()).decode() for p in photos)
    result = client.generate(agent, prompt, image_urls=images, image_detail="low", schema=SemanticSummary,
                             budget=GenerationBudget(12_288, budget), max_output_tokens=2_000)
    assert isinstance(result, SemanticSummary)
    evidence = [result.building_type, result.building_function, result.architectural_style, result.overall_shape,
                *result.material_palette, *result.color_palette, *result.spatial_relationships,
                *(component.evidence for component in result.semantic_components)]
    if (not set(result.supporting_image_ids) <= set(ids)
            or any(not set(item.image_ids) <= set(ids) or (item.status == "observed" and not item.image_ids)
                   for item in evidence)):
        raise ValueError("Model observations cite invalid image IDs.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result, "live_multiview"


class MockPlanner:
    """Deterministic comparison baseline. Geometry labels remain provisional."""

    def plan(self, tools: EditingTools, summary: SemanticSummary) -> EditPlan:
        tools.call("get_building_summary", {})
        regions = tools.call("list_regions", {}).data["regions"]
        palette = tools.call("get_available_block_palette", {}).data["palette"]
        if tools.config["features"]["geometry_input"]:
            tools.call("get_preview", {"view_name": "isometric"})
        if not (tools.config["features"]["semantic_region_grounding"] and tools.config["features"]["geometry_input"]):
            return EditPlan(edits=[])
        edits = []
        for item in regions:
            kind = item["candidate_kind"]
            if not item["editable"]:
                continue
            if kind == "upper_surface":
                label, target, search = "upper_roof_candidate", "minecraft:iron_block", ("dome", "roof")
            elif kind == "upward_surface":
                label, target, search = "roof_candidate", "minecraft:light_gray_concrete", ("roof", "wing")
            elif kind.startswith("wall_"):
                label, target, search = "exterior_wall_candidate", "minecraft:white_concrete", ("wall", "central block")
            else:
                continue
            if target not in palette:
                continue
            info = tools.call("inspect_region", {"region_id": item["region_id"]}).data
            evidence = [part.evidence.description for part in summary.semantic_components
                        if any(term in part.label.lower() for term in search)][:2]
            evidence.extend(item["evidence"])
            confidence = 0.55 if len(evidence) > 1 else 0.3
            region = tools.regions[item["region_id"]]
            tools.regions[region.region_id] = region.model_copy(update={
                "semantic_label": label, "proposed_materials": [target], "confidence": confidence,
                "evidence": evidence, "observation_status": "inferred",
            })
            if info["size"] <= tools.config["max_changes_per_action"]:
                edits.append(Edit(target_region=region.region_id, intention=f"Differentiate {label}", evidence=evidence,
                                  semantic_label=label,
                                  block_id=target, expected_effect="Material contrast while retaining every voxel",
                                  modifies_geometry=False, confidence=confidence, priority=1))
        return EditPlan(edits=edits)


def critic(tools: EditingTools) -> dict:
    geometry = tools.call("validate_geometry_preservation", {}).data
    blocks = tools.call("validate_block_states", {}).data
    openings = tools.call("validate_openings", {}).data
    functional = []
    if tools.config["features"]["functional_validation"]:
        for target in tools.config["reachability_targets"]:
            functional.append(tools.call("validate_reachability", target).data)
    return {"valid": geometry["valid"] and blocks["valid"] and openings["valid"]
            and all(item["reachable"] for item in functional),
            "geometry": geometry, "block_states": blocks, "openings": openings,
            "functional": {"checks": functional, "status": "checked" if functional else "no_targets"},
            "visual": {"status": "offline_previews" if tools.config["features"]["visual_feedback"] else "disabled",
                       "registered_photo_comparison": False}}


def execute(plan: EditPlan, tools: EditingTools) -> tuple[dict, int]:
    for attempt in range(1, tools.config["max_iterations"] + 1):
        checkpoint = len(tools.history)
        edits = [edit for edit in plan.edits if not edit.modifies_geometry]
        for edit in edits:
            # Leave a slot to undo each transaction and slots for the critic.
            reserve = 3 + len(tools.config["reachability_targets"]) + len(tools.history) - checkpoint + 1
            if len(tools.trace) + 1 + reserve > tools.limit:
                break
            tools.call("replace_region_material", {"region_id": edit.target_region, "block_id": edit.block_id})
        report = critic(tools)
        if report["valid"]:
            return report, attempt
        while len(tools.history) > checkpoint:
            tools.call("rollback_last_edit", {})
        if not tools.config["features"]["iterative_refinement"] or len(tools.trace) + 4 > tools.limit:
            return report, attempt
        # If a batch is rejected, retry a smaller priority-ordered batch after rollback.
        plan = EditPlan(edits=sorted(edits, key=lambda edit: -edit.priority)[:len(edits) // 2])
    return report, attempt


class LivePlanner:
    def __init__(self, client: OpenAIClient, agent: str, budget: float):
        self.client = client
        self.agent = agent
        self.budget = budget

    def plan(self, tools: EditingTools, summary: SemanticSummary) -> EditPlan:
        if not (tools.config["features"]["semantic_region_grounding"] and tools.config["features"]["geometry_input"]):
            return EditPlan(edits=[])
        candidates = tools.call("list_regions", {}).data
        state = tools.call("get_building_summary", {}).data
        palette = tools.call("get_available_block_palette", {}).data
        overlays = [tools.output / "semantic_regions_preview.png", tools.output / "before_front.png"]
        images = tuple("data:image/png;base64," + base64.b64encode(path.read_bytes()).decode() for path in overlays)
        prompt = ("Plan conservative material-only edits for these geometry candidate regions. First image is the "
                  "region overlay and second is the front view. Photo registration is unverified. Use only existing "
                  "region IDs and allowed block IDs. Skip regions with weak evidence. Do not mark uncertain "
                  "windows or other precise structures as confirmed. Return at most six edits.\n"
                  + json.dumps({"semantic_summary": summary.model_dump(mode="json"), "regions": candidates,
                                "building": state, "palette": palette}))
        result = self.client.generate(self.agent, prompt, schema=EditPlan, image_urls=images, image_detail="low",
                                      budget=GenerationBudget(8192, self.budget / 2), max_output_tokens=1600)
        assert isinstance(result, EditPlan)
        edits = []
        for edit in result.edits[:6]:
            region = tools.regions.get(edit.target_region)
            if (region is None or not region.editable or edit.modifies_geometry
                    or not tools.valid_state(edit.block_id) or edit.block_id == "minecraft:air"
                    or any(item.target_region == edit.target_region for item in edits)):
                continue
            region.semantic_label = edit.semantic_label
            region.confidence = edit.confidence
            region.observation_status = "inferred"
            region.evidence.extend(edit.evidence)
            region.proposed_materials = [edit.block_id]
            edits.append(edit)
        return EditPlan(edits=edits)

    def execute(self, plan: EditPlan, tools: EditingTools) -> tuple[dict, int]:
        allowed = {(edit.target_region, edit.block_id) for edit in plan.edits}
        names = ("list_regions", "inspect_region", "get_region_materials", "get_floorplan",
                 "get_edit_diff", "replace_region_material")
        specifications = [{"type": "function", "name": name, "description": name.replace("_", " "),
                           "parameters": TOOLS[name].model_json_schema(), "strict": False} for name in names]
        feedback = []
        iteration = 0
        # Reserve half the budget for planning. At most two model tool turns use the rest.
        for iteration in range(1, min(2, tools.config["max_iterations"]) + 1):
            if not allowed or len(tools.trace) + 6 >= tools.limit:
                break
            prompt = ("Use local tools to execute the material-only approved plan. Observe tool results before "
                      "additional edits. Use only region/block pairs in the plan. Stop when satisfied.\n"
                      + json.dumps({"plan": plan.model_dump(mode="json"), "feedback": feedback}))
            calls = self.client.tool_turn(self.agent, prompt, specifications, GenerationBudget(6144, self.budget / 4))
            if not calls:
                break
            for call in calls[:4]:
                reserved = 3 + len(tools.config["reachability_targets"]) + len(tools.history) + 1
                if len(tools.trace) + 1 + reserved > tools.limit:
                    break
                name, args = call["name"], call["arguments"]
                if name not in names or not isinstance(args, dict):
                    continue
                pair = (args.get("region_id"), args.get("block_id"))
                if name == "replace_region_material" and (not all(isinstance(v, str) for v in pair) or pair not in allowed):
                    feedback.append({"tool": name, "ok": False, "error": "Pair outside approved plan"})
                    continue
                result = tools.call(name, args)
                if name == "replace_region_material" and result.ok:
                    allowed.discard(pair)
                feedback.append({"tool": name, **result.model_dump(mode="json")})
            if not tools.config["features"]["iterative_refinement"]:
                break
        report = critic(tools)
        if not report["valid"]:
            while tools.history:
                tools.call("rollback_last_edit", {})
        return report, iteration

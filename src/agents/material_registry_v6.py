"""Frozen Luna material decisions and provenance for paired V6 runs."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from src.agents.functional_agent import LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.openai_client import OpenAIClient, load_settings
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.budget import M17_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import model_settings, read_yaml
from src.experiments.schemas import MethodConfig, StrictConfig
from src.minecraft.block_data import BlockData
from src.minecraft.functional_blocks import full_support, resolve

CONFIG = Path("configs/agents/v6/canonicalization.yml")
PROMPT = Path("prompts/semantic_agent/v6/materials.md")
ROLES = ("main_wall", "main_roof", "raised_wall", "raised_roof", "foundation")


class MaterialChoice(StrictConfig):
    role: str
    component_id: str
    canonical_block: str | None
    confidence: Literal["high", "medium", "low"]
    evidence: str


class MaterialPlan(StrictConfig):
    components: list[MaterialChoice]


def role_entries(perception):
    result = {}
    for role in ROLES:
        matches = [(key, item) for key, item in perception.items()
                   if item["structural_role"] == role and item["presence"] == "present"]
        if matches:
            key, item = min(matches, key=lambda pair: (pair[1]["semantic_type"] == "tower", pair[0]))
            result[role] = {"id": key, **item}
    return result


def validate_plan(plan, entries, palette):
    items = {}
    for item in plan.components:
        role, block = item.role, item.canonical_block
        prior = entries.get(role)
        if (not prior or role in items or item.component_id not in {prior["id"], prior.get("component_id")}
                or not item.evidence.strip()):
            raise ValueError("Material decision must identify each expected reference component exactly once.")
        if block is not None and (block not in palette or resolve(block) != block or not full_support(block)):
            raise ValueError("Canonical material is outside the valid full-cube palette.")
        items[role] = {**item.model_dump(), "component_id": prior["id"],
                       "canonical_block": block if item.confidence != "low" else None,
                       "semantic_category": prior["semantic_type"], "reference_appearance": prior["appearance"],
                       "observed_color": prior["appearance"]["observed_color"],
                       "material_family": prior["appearance"]["material_family"],
                       "reference_evidence": prior["evidence_ids"]}
    if items.keys() != entries.keys():
        raise ValueError("Material decision does not cover the requested component IDs.")
    return items


def inputs(config=CONFIG):
    opts = read_yaml(config)
    baseline, reference = Path(opts["baseline"]), Path(opts["reference"])
    if (sha256_file(baseline), sha256_file(reference)) != (opts["baseline_sha256"], opts["reference_sha256"]):
        raise ValueError("Baseline or publisher reference differs from the pinned V5 input.")
    if sha256_file(Path(opts["input_ply"])) != opts["input_ply_sha256"]:
        raise ValueError("Source PLY differs from the pinned dataset.")
    data = BlockData.load_npz(baseline)
    if len(data.coordinates) != opts["occupied_count"]:
        raise ValueError("Baseline occupied count differs from the archived experiment.")
    index = load_json(Path(opts["seed_index"]))
    run = Path(index["V5 boxes"])
    best = load_json(run / "best_checkpoint.json")
    chain = resume_chain(Path(best["path"]), best["identity"])
    identity = best["identity"]
    if (identity["initial_sha256"] != opts["baseline_sha256"] or identity["model"] != "gpt-6-luna"
            or identity["references"] != [opts["reference_sha256"]] or len(chain) < 2):
        raise ValueError("Shared seed checkpoint is not a validated Luna run on this Baseline.")
    seed = Path(chain[1]["path"])
    semantics = load_json(seed / "component_registry.json")
    entries = role_entries(semantics)
    rgb = load_json(baseline.with_name("conversion_report.json"))["palette"]["rgb"]
    colors = {key: rgb[key] for key in opts["surface_materials"] if resolve(key) == key and full_support(key)}
    if colors.keys() != set(opts["surface_materials"]):
        raise ValueError("Missing Java full-cube color swatch.")
    return SimpleNamespace(opts=opts, baseline=baseline, reference=reference, data=data, seed=seed, entries=entries,
                           semantics=semantics, colors=colors, render_palette=rgb, config=config)


def prepare_materials(source, shared):
    ledger = BudgetLedger(Path("outputs/budget") / PILOT_CAMPAIGN)
    ledger_data = load_json(ledger.path)
    budget = BudgetLedger.summary(ledger_data)
    if budget["unknown_or_in_progress_pairs"] or budget["working_remaining_usd"] <= 0:
        raise ValueError("M-17 requires settled historical requests and working headroom.")
    cfg = MethodConfig(method="llm", mode="live")
    profile, issue = model_settings(Path.cwd(), cfg, source.opts["model_profile"])
    if issue or not profile or profile.model_id != "gpt-6-luna":
        raise ValueError("M-17 requires the verified gpt_a Luna profile.")
    recorded = shared / "live_responses/01_canonical_materials.json"
    if shared.is_dir():
        logs = [json.loads(line) for line in (shared / "api_usage.jsonl").read_text(encoding="utf-8").splitlines()]
        counts = [row for row in logs if row["endpoint"] == "responses.input_tokens.count" and row["status"] == "allowed"]
        generations = [row for row in logs if row["endpoint"] == "responses" and row["status"] == "completed"
                       and row["response_model"] == profile.model_id and row["reasoning_effort"] == profile.reasoning_effort]
        matches = [row for row in ledger_data["requests"] if row["phase"] == M17_PHASE and row["status"] == "settled"
                   and row.get("actual_http_rows") == logs]
        if not recorded.is_file() or len(counts) != 1 or len(generations) != 1 or len(matches) != 1:
            raise ValueError("Incomplete shared material request. Existing records cannot be replayed automatically.")
        response = MaterialPlan.model_validate(load_json(recorded))
        usage = {**generations[0], "requests": len(logs), "generation_requests": 1,
                 "campaign_accounted_usd": matches[0]["accounted_usd"], "reused_settled_request": True}
    else:
        api = OpenAIClient(load_settings()).client
        if str(api.base_url).rstrip("/") != "https://api.openai.com/v1" or api.models.retrieve(profile.model_id).id != profile.model_id:
            raise ValueError("The official API did not confirm Luna model access.")
        shared.mkdir(parents=True, exist_ok=False)
        write_json(shared / "starting_budget.json", budget)
        policy = EditPolicy.model_validate({**read_yaml(Path("configs/agents/v3/editing_policy.yml")),
                                           "max_output_tokens": 2600, "max_requests": 2})
        context = SimpleNamespace(model=profile.model_copy(update={"api_budget_usd": .25}), root=Path.cwd(),
                                  live_opt_in=True, output_dir=shared, campaign_id=PILOT_CAMPAIGN, budget_phase=M17_PHASE)
        decision = LiveDecision(context, policy, shared)
        payload = {"components": source.entries, "java_full_cube_palette_rgb": source.colors}
        prompt = PROMPT.read_text(encoding="utf-8") + "\n" + json.dumps(payload, ensure_ascii=False)
        response = decision.request("canonical_materials", prompt, MaterialPlan, (image_input(source.reference),))
        usage = decision.usage()
    registry = validate_plan(response, source.entries, source.colors)
    manifest = {"model_id": profile.model_id, "reasoning_effort": profile.reasoning_effort,
                "baseline_sha256": source.opts["baseline_sha256"], "reference_sha256": source.opts["reference_sha256"],
                "cached_perception_sha256": object_hash(source.semantics), "prompt_sha256": sha256_file(PROMPT),
                "palette_sha256": object_hash(source.colors), "responses_model_access": "verified"}
    write_json(shared / "api_summary.json", usage)
    write_json(shared / "canonical_material_registry.json", {"identity": manifest, "components": registry})


def load_materials(source, path):
    document = load_json(path)
    identity = document["identity"]
    if (identity["model_id"] != "gpt-6-luna" or identity["baseline_sha256"] != source.opts["baseline_sha256"]
            or identity["reference_sha256"] != source.opts["reference_sha256"]
            or identity["cached_perception_sha256"] != object_hash(source.semantics)
            or identity["palette_sha256"] != object_hash(source.colors)):
        raise ValueError("Frozen material registry is incompatible with the paired inputs.")
    rows = [{key: row[key] for key in MaterialChoice.model_fields} for row in document["components"].values()]
    if validate_plan(MaterialPlan.model_validate({"components": rows}), source.entries, source.colors) != document["components"]:
        raise ValueError("Frozen material registry does not match its verified semantics.")
    return document

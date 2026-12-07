"""Verify the M-16 inputs and archive one real Astra publisher perception for both conditions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from src.agents.functional_agent import LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.openai_client import OpenAIClient, load_settings
from src.agents.semantic_v4 import ONTOLOGY, Perception, registry
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import BudgetLedger
from src.experiments.registry import read_yaml
from src.experiments.runner import plan_run
from src.minecraft.block_data import BlockData

BASELINE = Path("outputs/gaussian_conversion/demo-building/resolution_64/block_data.npz")
REPORT = Path("outputs/reports/m16-astra")
FROZEN = "7ccdbb6f8c532d9b298a6eb7cbacef71ca13dcb0"
BASELINE_SHA = "88a8c2d0fdb11c84ce46e0b9dab29a600d490945e2b98be58ba5732253c22373"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    plan = plan_run("demo-building", "llm", 64, "cpu", live_opt_in=True,
                    config_path=Path("configs/experiments/llm_v5_astra.yml"))
    if plan.requirements:
        raise ValueError(" ".join(plan.requirements))
    baseline = BlockData.load_npz(BASELINE)
    assert sha256_file(BASELINE) == BASELINE_SHA and len(baseline.coordinates) == 7972
    reference = plan.references[0]
    old_index = load_json(Path("outputs/reports/agent-v4/run_index.json"))
    archived = Path(old_index["runs"]["V4 boxes"])
    luna_identity = load_json(archived / "shared_evidence.json")
    assert luna_identity["reference_sha256"] == [sha256_file(reference)]
    ledger = Path("outputs/budget") / plan.campaign_id / "budget_ledger.json"
    starting_budget = BudgetLedger.summary(load_json(ledger))
    assert starting_budget["unknown_or_in_progress_pairs"] == 0
    assert (starting_budget["authorized_ceiling_usd"], starting_budget["working_ceiling_usd"]) == (6, 5.8)
    prompt = Path("prompts/semantic_agent/v4/perception.md")
    assert sha256_file(prompt) == luna_identity["request_prompt_sha256"]["perception"]
    assert sha256_file(Path("src/agents/semantic_v4.py")) == luna_identity["schema_sha256"]
    print(json.dumps({"initial_sha256": BASELINE_SHA, "reference": str(reference), "budget": starting_budget}))
    if not args.live:
        return
    folder = REPORT / "shared"
    folder.mkdir(parents=True, exist_ok=False)
    settings = load_settings(plan.root)
    official = OpenAIClient(settings).client
    if str(official.base_url).rstrip("/") != "https://api.openai.com/v1":
        raise ValueError("M-16 metadata and generations require the official OpenAI endpoint.")
    available = official.models.retrieve(plan.model.model_id).id
    if available != plan.model.model_id:
        raise ValueError("OpenAI did not return the requested model ID.")
    write_json(folder / "access.json", {"model": available, "endpoint": "models.retrieve", "status": "verified"})
    profile = plan.model.model_copy(update={"max_output_tokens": 5000, "api_budget_usd": .25})
    context = SimpleNamespace(model=profile, root=plan.root, live_opt_in=True, output_dir=folder,
                              campaign_id=plan.campaign_id, budget_phase="m16_perception")
    policy = EditPolicy.model_validate({**read_yaml(Path("configs/agents/v3/editing_policy.yml")),
                                       "max_output_tokens": 5000, "max_requests": 2})
    decision = LiveDecision(context, policy, folder)
    request = prompt.read_text(encoding="utf-8") + "\n" + json.dumps(
        {"ontology": ONTOLOGY, "reference_ids": ["reference_01"]}, ensure_ascii=False)
    perception = decision.request("perception", request, Perception, (image_input(reference),))
    entries, tasks = registry(perception, {"reference_01"})
    write_json(folder / "semantic_perception.json", perception.model_dump(mode="json"))
    write_json(folder / "component_registry.json", entries)
    write_json(folder / "localization_tasks.json", tasks)
    write_json(folder / "model_usage.json", decision.usage())
    write_json(folder / "perception_manifest.json", {
        "frozen_revision": FROZEN, "initial_sha256": BASELINE_SHA, "reference_sha256": [sha256_file(reference)],
        "model": available, "reasoning": profile.reasoning_effort, "service_tier": "default",
        "prompt_sha256": sha256_file(prompt), "registry_sha256": sha256_file(folder / "component_registry.json"),
        "perception_sha256": sha256_file(folder / "semantic_perception.json"),
        "starting_budget": starting_budget,
    })


if __name__ == "__main__":
    main()

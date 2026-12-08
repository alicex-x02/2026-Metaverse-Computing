"""Audit, prepare and execute the paired Seem Kirke V6 material-only experiment."""

import argparse
import json
from pathlib import Path

from src.agents.canonicalization_agent_v6 import VARIANTS, run
from src.agents.grounding.canonicalization_v6 import build_domains, local_states
from src.agents.material_registry_v6 import (
    CONFIG,
    inputs,
    load_materials,
    prepare_materials,
)
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import BudgetLedger
from src.experiments.registry import read_yaml
from src.minecraft.block_data import BlockData

REPORT = Path("outputs/reports/agent-v6")


def audit(source):
    domains = build_domains(source)
    checks = load_json(Path("outputs/reports/agent-v3/prior_artifact_hashes.json"))
    if any(sha256_file(Path(path)) != digest for path, digest in checks.items()):
        raise ValueError("An archived V1–V4 artifact hash changed.")
    conditions = load_json(Path("outputs/reports/m16-astra/run_index.json"))
    historical = {}
    old_sources = read_yaml(Path("configs/agents/v3/component_policy.yml"))["replaceable_sources"]
    baseline = local_states(source.data)
    for label, path in conditions.items():
        run_dir = Path(path)
        final, best = (load_json(run_dir / name) for name in ("final_checkpoint.json", "best_checkpoint.json"))
        resume_chain(Path(final["path"]), final["identity"])
        checkpoint = Path(best["path"])
        states = local_states(BlockData.load_npz(checkpoint / "block_data.npz"))
        log = load_json(checkpoint / "executed_actions.json")
        entries = load_json(checkpoint / "component_registry.json")
        assigned = load_json(checkpoint / "grounding_results.json")["fused"]
        relevant = {}
        for row in log:
            if row["status"] != "validated":
                continue
            key = row["instance_id"]
            role = entries[key]["structural_role"]
            accepted = set(map(tuple, assigned[key]["accepted"]))
            not_assigned = {p for p in states if domains.eligible[role][p] and p not in accepted}
            material = row["material"]
            residual_in = {p for p in accepted if states[p] != material}
            sources = old_sources["roof" if role.endswith("roof") else "wall"]
            relevant[role] = {"accepted_scope": len(accepted), "residual_inside_old_scope": sum(
                states[p] != material for p in accepted), "new_proxy_outside_old_scope": len(not_assigned),
                    "old_source_allowlist_excluded": sum(baseline[p].partition("[")[0] not in sources for p in residual_in),
                    "noncanonical_in_new_proxy_outside_old_scope": sum(states[p] != material for p in not_assigned)}
        historical[label] = {"roles": relevant, "selected_checkpoint": best["number"],
                             "export_sha256": sha256_file(run_dir / "final/block_data.npz"),
                             "action_statuses": [row["status"] for row in log]}
    budget_file = Path("outputs/budget/kirke-live-pilot-v1/budget_ledger.json")
    return {"baseline_sha256": source.opts["baseline_sha256"], "reference_sha256": source.opts["reference_sha256"],
            "source_ply_sha256": source.opts["input_ply_sha256"],
            "baseline_blocks": len(source.data.coordinates), "historical_hashes_verified": len(checks),
            "historical": historical, "adjacent_air_cells": int(domains.gaps.sum()),
            "seeds": {role: int(mask.sum()) for role, mask in domains.seed.items()},
            "eligible": {role: int(mask.sum()) for role, mask in domains.eligible.items()},
            "protected": {role: int(mask.sum()) for role, mask in domains.protected.items()},
            "conflicts": int(domains.conflicts.sum()), "budget": BudgetLedger.summary(load_json(budget_file))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "materials", "run"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--live", action="store_true", help="Explicit Luna opt-in for the shared materials step.")
    args = parser.parse_args()
    source = inputs(args.config)
    shared = args.report / "shared"
    registry = shared / "canonical_material_registry.json"
    if args.action == "audit":
        report = audit(source)
        args.report.mkdir(parents=True, exist_ok=True)
        write_json(args.report / "preflight_audit.json", report)
        print(json.dumps(report, indent=2))
    if args.action == "materials":
        if not args.live:
            parser.error("Shared paid materials requires --live.")
        if registry.is_file():
            load_materials(source, registry)
            print(f"Reusing verified {registry}")
        else:
            prepare_materials(source, shared)
            print(f"Created {registry}")
    if args.action == "run":
        if args.live:
            parser.error("The V6 trajectories use the frozen material decisions and run offline.")
        if not args.variant:
            parser.error("run requires --variant.")
        data = load_materials(source, registry)
        output = run(source, data, registry, args.report / "runs", args.variant, resuming=args.resume_checkpoint)
        print(output)


if __name__ == "__main__":
    main()

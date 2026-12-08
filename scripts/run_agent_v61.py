"""Audit and execute independently versioned V6.1 Seem Kirke roof ablations."""

import argparse
from pathlib import Path

import numpy as np

from src.agents.canonicalization_agent_v61 import VARIANTS, read_masks, run
from src.agents.grounding.canonicalization_v6 import build_domains
from src.agents.grounding.steep_roof_v61 import audit_old, infer
from src.agents.material_registry_v6 import inputs
from src.agents.refinement_v5 import resume_chain
from src.agents.roof_materials_v61 import live_materials, prepare_evidence
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml

REPORT = Path("outputs/reports/agent-v6-1")
CONFIG = Path("configs/agents/v6_1/roof.yml")


def loaded(opts):
    source = inputs()
    history = Path(load_json(Path(opts["historical_index"]))["V6 Boxes"])
    best = load_json(history/"best_checkpoint.json")
    final = load_json(history/"final_checkpoint.json")
    resume_chain(Path(final["path"]), final["identity"])
    path = Path(best["path"])/"completed_component_masks.npz"
    memory = load_json(Path(best["path"])/"agent_memory.json")
    if sha256_file(path) != memory["mask_file_sha256"] or sha256_file(history/"completed_component_masks.npz") != sha256_file(path):
        raise ValueError("Archived V6 selected masks do not match their checkpoint seal.")
    historical = read_masks(history/"frozen_evaluation_masks.npz")
    old = read_masks(path)
    domains = build_domains(source)
    if not all(np.array_equal(mask, domains.eligible[key]) for key, mask in historical.items()):
        raise ValueError("Historical denominator did not reproduce from the pinned input.")
    roof = infer(source.data, domains, opts)
    return source, history, old, historical, domains, roof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "materials", "run"))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    opts = read_yaml(CONFIG)
    source, history, old, frozen, domains, roof = loaded(opts)
    shared = REPORT/"shared"
    if args.action == "audit":
        checks = load_json(Path("outputs/reports/agent-v3/prior_artifact_hashes.json"))
        if any(sha256_file(Path(path)) != digest for path, digest in checks.items()):
            raise ValueError("Historical artifact hash mismatch.")
        audit = audit_old(domains, old, roof)
        occupied_y = source.data.coordinates[:, 1]
        low = np.arange(source.data.dimensions[1])[None, :, None] <= occupied_y.min()+max(1, int(.05*np.ptp(occupied_y)))
        unassigned = ~np.logical_or.reduce(list(old.values()))
        amid = np.logical_or.reduce(list(domains.protected.values()))
        audit.update(historical_hashes_verified=len(checks), historical_full_candidates=sum(int(x.sum()) for x in frozen.values()),
                     protected_historical=int(amid.sum()), perimeter_unassigned=int((domains.visible & low & unassigned & ~amid).sum()),
                     foundation_eligible=int(frozen["foundation"].sum()), foundation_extra_supported=int(
                         (domains.eligible["foundation"] & unassigned).sum()))
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(REPORT/"domain_audit.json", audit)
        print({k: len(v) if isinstance(v, list) else v for k,v in audit.items()})
        return
    choices = {key: row["canonical_block"] for key, row in load_json(history/"canonical_material_registry.json")["components"].items()}
    if args.action == "materials":
        evidence = prepare_evidence(source, opts, shared)
        if args.live:
            print(live_materials(source, shared, evidence, choices)["decision"])
        return
    if args.live or not args.variant:
        parser.error("run requires --variant and always runs offline.")
    if args.variant != "geometry-only":
        frozen_materials = load_json(shared/"canonical_material_registry.json")
        if frozen_materials["reference_sha256"] != source.opts["reference_sha256"]:
            raise ValueError("Roof registry was not derived from this publisher reference.")
        choices = frozen_materials["components"]
    print(run(source, opts, roof, domains, history, old, frozen, shared, choices, args.variant, REPORT,
              resume=args.resume_checkpoint))


if __name__ == "__main__":
    main()

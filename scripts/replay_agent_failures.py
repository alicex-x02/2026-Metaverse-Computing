"""Replay actual V1 descriptive labels without relabeling arbitrary spatial identities."""

import argparse
from pathlib import Path

from src.agents.functional_tools import EditPolicy, Patch
from src.agents.grounding.geometry_provider import ground
from src.agents.grounding.identity import RegionAlignment, align
from src.agents.semantic_editing import Alignment
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml


def replay(run: Path, output: Path):
    raw = run / "initial_plan.json"
    prior = load_json(raw)
    examples = [a for a in prior["alignments"] if "nave roof" in a["component"].lower() and a["region_ids"]]
    if not examples:
        raise ValueError("Expected a historical nave roof example in the provided V1 plan.")
    cfg = EditPolicy.model_validate(read_yaml(Path("configs/agents/v2/editing_policy.yml")))
    rows = []
    for item in examples:
        old = Alignment.model_validate(item)
        key = old.region_ids[0]
        regions = {key: Patch({(1, 1, 1)}, "roof", "roof", geometry_metadata={"views": ["front"]})}
        old_record = ground(regions, [old], {"S1"}, {"roof"}, {"front", "isometric", "back", "right", "top"})
        # An explicit regression fixture maps the observed roof description to a C ID. No auto-migration.
        comp = {"C001": {"component_id": "C001", "semantic_type": "roof", "evidence": {"status": "observed"},
                         "evidence_ids": ["S1"]}}
        new = RegionAlignment(component_id="C001", region_id=key, semantic_type="roof", evidence_ids=["S1", "front"],
                              confidence=old.confidence, reason="explicit regression fixture")
        rows.append({"original": old_record, "replayed": align(regions, comp, [new], {"S1"}, {"front"}, cfg)})
    write_json(output, {"source": str(raw), "source_sha256": sha256_file(raw), "fixture_scope": "identity only", "replay": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.v1_run, args.output)

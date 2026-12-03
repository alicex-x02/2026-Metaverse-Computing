"""Select one locally actionable SAM candidate per type for the planner token budget."""

import argparse
from pathlib import Path

from src.agents.functional_tools import EditPolicy
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml


def select(root: Path, policy_path: Path) -> dict:
    source = root / "grounding_manifest.json"
    manifest = load_json(source)
    policy = EditPolicy.model_validate(read_yaml(policy_path))
    if manifest["version"] != 2:
        raise ValueError("Expected a validated automatic V2 mask bundle.")
    by_type = {}
    for row in manifest["regions"]:
        if 0 < row["voxel_count"] <= policy.max_material_patch:
            by_type.setdefault(row["label"], []).append(row)
    selected = [max(rows, key=lambda r: (r["multi_view_supported_voxels"], len(r["masks"]), r["region_id"]))
                for _, rows in sorted(by_type.items())]
    if not selected:
        raise ValueError("No registered region fits the local patch cap.")
    output = root / "planner_manifest.json"
    if output.exists():
        raise FileExistsError(output)
    body = {**manifest, "regions": selected, "all_regions_manifest_sha256": sha256_file(source),
            "selection": "one candidate per semantic type, most multi-view supported voxels under the local patch cap",
            "policy_sha256": sha256_file(policy_path)}
    write_json(output, body)
    return body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path("configs/agents/v2/editing_policy.yml"))
    args = parser.parse_args()
    result = select(args.views, args.policy)
    print([r["region_id"] for r in result["regions"]])

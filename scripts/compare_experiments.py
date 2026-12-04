"""Report comparable Reality2Craft runs without mixing initial conditions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance
from uuid import uuid4

from src.experiments.artifacts import load_json, object_hash, write_json
from src.experiments.registry import ROOT
from src.geometry.editing_preview import montage

COHORT = ("scene_id", "input_fingerprint", "resolution", "backend", "initial_block_data_sha256")
FILTERS = ("scene_id", "input_fingerprint", "method", "model", "resolution", "backend", "status", "agent_version")
METRICS = ("initial_block_count", "final_block_count", "added_blocks", "removed_blocks", "material_changes",
           "occupancy_iou_against_initial", "connected_component_count", "isolated_block_ratio",
           "largest_connected_component_ratio", "runtime_seconds", "output_file_size_bytes", "api_cost_usd")


def collect(root: Path, filters: dict) -> tuple[list[dict], list[dict]]:
    rows = []
    complete = defaultdict(list)
    def matches(row, field, value):
        if field == "backend" and value in {"cpu", "gpu", "auto"}:
            return row["requested_backend"] == value or (value == "cpu" and row["backend"] == "numpy-center-cpu-development")
        return row[field] == value
    for config_path in sorted(root.glob("*/*/resolution_*/*/*/*/run_config.json")):
        run = config_path.parent
        config = load_json(config_path)
        status = load_json(run / "status.json") if (run / "status.json").is_file() else {"status": "unavailable"}
        metrics = load_json(run / "metrics.json") if (run / "metrics.json").is_file() else {}
        manifest = load_json(run / "input_manifest.json") if (run / "input_manifest.json").is_file() else {}
        usage = metrics.get("model_usage") or {}
        row = {
            **{key: config[key] for key in COHORT[:-1]}, "method": config["method"], "mode": config["mode"],
            "model": config["model_request"], "resolved_model_id": config["resolved_model_id"],
            "agent_version": config.get("agent_version") or ("v1" if config["method"] != "baseline" else None),
            "actual_model_id": config["actual_model_id"], "requested_backend": config["requested_backend"],
            "status": status["status"], "initial_block_data_sha256": manifest.get("initial_block_data_sha256"),
            "run_id": config["run_id"], "run_dir": str(run), "preview": str(run / "preview.png"),
            **{key: metrics.get(key) for key in METRICS}, "api_cost_usd": usage.get("cost_usd"),
        }
        if any(value is not None and not matches(row, key, value) for key, value in filters.items()):
            continue
        rows.append(row)
        if row["status"] == "completed" and all(row[key] is not None for key in COHORT):
            condition = object_hash({key: config.get(key) for key in (
                "mode", "model_profile", "resolved_model_id", "experiment_config", "agent_config_sha256",
                "seed_applied", "agent_version", "prompt_hashes", "policy_sha256", "agent_code_sha256",
                "component_policy_sha256", "sam_manifest_sha256",
            )})
            complete[(*[row[key] for key in COHORT], row["method"], row["model"], condition)].append(row)
    groups = []
    for group, runs in complete.items():
        cohort = dict(zip(COHORT, group[:len(COHORT)], strict=True))
        method, model, condition = group[len(COHORT):]
        values = {}
        for key in METRICS:
            samples = [row[key] for row in runs if row[key] is not None]
            values[key] = {"n": len(samples), "mean": mean(samples) if samples else None,
                           "sample_variance": variance(samples) if len(samples) > 1 else None}
        groups.append({"cohort": cohort, "method": method, "model": model, "condition_sha256": condition,
                       "mode": runs[0]["mode"], "agent_version": runs[0]["agent_version"],
                       "repeats": len(runs), "metrics": values})
    return rows, groups


def compare(root: Path, output: Path, filters: dict, *, previews: bool = True) -> dict:
    rows, groups = collect(root, filters)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", {"runs": rows, "groups": groups, "filters": filters})
    fields = list(rows[0]) if rows else [*FILTERS, "run_id", "run_dir", *METRICS]
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Experiment comparison", "", f"Matched runs {len(rows)}", ""]
    for group in groups:
        cohort = group["cohort"]
        metrics = group["metrics"]
        lines.extend([f"## {cohort['scene_id']} · {cohort['resolution']} blocks · {group['method']}", "",
                      f"- Input fingerprint `{cohort['input_fingerprint']}`",
                      f"- Initial NPZ SHA-256 `{cohort['initial_block_data_sha256']}`",
                      f"- Backend `{cohort['backend']}`",
                      f"- Mode `{group['mode']}`, profile `{group['model'] or 'no_model'}`",
                      f"- Repeats {group['repeats']}",
                      f"- Mean final block count {metrics['final_block_count']['mean']}",
                      f"- Final block count sample variance {metrics['final_block_count']['sample_variance']}", ""])
    for row in rows:
        if row["status"] != "completed":
            lines.append(f"- `{row['run_id']}` · {row['method']} · {row['status']}")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if previews:
        images = defaultdict(list)
        for row in rows:
            image = Path(row["preview"])
            if row["status"] == "completed" and image.is_file() and all(row[key] is not None for key in COHORT):
                cohort = tuple(row[key] for key in COHORT)
                images[cohort].append((f"{row['method']} | {row['model'] or 'no_model'} | {row['run_id'][-8:]}", image))
        for cohort, panels in images.items():
            montage(panels, output / f"preview-{object_hash(cohort)[:16]}.png", min(3, len(panels)), 440, 330)
    return {"runs": len(rows), "groups": len(groups), "report_dir": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scene", dest="scene_id")
    parser.add_argument("--input-fingerprint")
    parser.add_argument("--method")
    parser.add_argument("--agent-version", choices=("v1", "v2", "v3"))
    parser.add_argument("--model")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--backend")
    parser.add_argument("--status")
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()
    output = args.output or ROOT / "outputs/reports" / f"comparison-{uuid4().hex}"
    filters = {key: getattr(args, key) for key in FILTERS}
    try:
        result = compare(args.input.resolve(), output.resolve(), filters, previews=not args.no_previews)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Saved {result['runs']} runs in {result['groups']} groups to {result['report_dir']}")


if __name__ == "__main__":
    main()

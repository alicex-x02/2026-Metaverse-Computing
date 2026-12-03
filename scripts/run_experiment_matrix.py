"""Expand a comparison matrix and run its available combinations sequentially."""

import argparse
import json
from itertools import product
from pathlib import Path
from uuid import uuid4

from src.experiments.artifacts import write_json
from src.experiments.registry import ROOT, read_yaml
from src.experiments.runner import execute_plan, plan_run
from src.experiments.schemas import MatrixConfig


def run_matrix(config: MatrixConfig, output: Path, *, dry_run: bool = False, root: Path = ROOT,
               live_opt_in: bool = False, campaign_id: str = "kirke-live-pilot-v1") -> dict:
    rows = []
    seen = set()
    for scene, resolution, method in product(config.scenes, config.resolutions, config.methods):
        for model in method.models or [None]:
            condition = (scene, resolution, method.id, model, method.config)
            if condition in seen:
                continue
            seen.add(condition)
            try:
                plan = plan_run(scene, method.id, resolution, config.backend, model=model, config_path=method.config,
                                seed=config.seed, root=root, live_opt_in=live_opt_in, campaign_id=campaign_id,
                                budget_phase="sam" if method.id == "llm_sam" and method.config is None else "comparison")
                row = plan.describe()
                row["requested_repeats"] = config.repeats
                row["scheduled_repeats"] = (1 if method.id == "baseline" else config.repeats) if plan.status == "ready" else 0
                if not dry_run:
                    row["runs"] = execute_plan(plan, output, repeats=config.repeats)
            except (KeyError, OSError, TypeError, ValueError) as error:
                row = {"scene_id": scene, "resolution": resolution, "method": method.id, "model_request": model,
                       "status": "blocked", "requirements": [str(error)], "scheduled_repeats": 0}
            rows.append(row)
    result = {"dry_run": dry_run, "combinations": rows}
    if not dry_run:
        folder = output / "_matrices"
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"{uuid4().hex}.json"
        result["matrix_report"] = str(file)
        write_json(file, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true", help="Explicit opt-in to paid generation for live rows.")
    parser.add_argument("--campaign", default="kirke-live-pilot-v1")
    args = parser.parse_args()
    try:
        config = MatrixConfig.model_validate(read_yaml(args.config))
        report = run_matrix(config, args.output.resolve(), dry_run=args.dry_run,
                            live_opt_in=args.live, campaign_id=args.campaign)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Plan or run a local Reality2Craft experiment."""

import argparse
import json
from pathlib import Path

from src.experiments.budget import LIMITS
from src.experiments.registry import ROOT
from src.experiments.runner import execute_plan, plan_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--method", required=True, choices=("baseline", "llm", "llm_sam"))
    parser.add_argument("--model")
    parser.add_argument("--resolution", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--backend", choices=("cpu", "auto", "gpu"), default="cpu")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--agent-version", choices=("v1", "v2", "v3", "v4", "v5"))
    parser.add_argument("--max-iterations", type=int, choices=(1, 3, 5, 10))
    parser.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/experiments")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true", help="Explicit opt-in to paid generation for Method 02 or 03.")
    parser.add_argument("--campaign", default="kirke-live-pilot-v1")
    parser.add_argument("--budget-phase", choices=tuple(LIMITS))
    parser.add_argument("--focus-run", type=Path, help="Replay V4 perception and target unresolved surfaces from this completed run.")
    args = parser.parse_args()
    try:
        if args.repeat < 1:
            raise ValueError("Repeat count must be positive.")
        config = args.config
        if config is None and args.agent_version in {"v2", "v3", "v4", "v5"} and args.method != "baseline":
            config = Path(f"configs/experiments/{args.method}_{args.agent_version}.yml")
        plan = plan_run(args.scene, args.method, args.resolution, args.backend, input_dir=args.input_dir,
                        model=args.model, config_path=config, seed=args.seed, live_opt_in=args.live, focus_run=args.focus_run,
                        max_iterations=args.max_iterations, early_stopping=args.early_stopping,
                        resume_checkpoint=args.resume_checkpoint,
                        campaign_id=args.campaign, budget_phase=args.budget_phase or
                        ("sam" if args.method == "llm_sam" and config is None else "comparison"))
        if args.agent_version and args.method != "baseline" and plan.config.agent_version != args.agent_version:
            raise ValueError("The requested Agent version differs from the Method config.")
        if args.dry_run:
            print(json.dumps({**plan.describe(), "requested_repeats": args.repeat}, ensure_ascii=False, indent=2))
            return
        if args.live:
            print(json.dumps(plan.describe(), ensure_ascii=False, indent=2), flush=True)
        results = execute_plan(plan, args.output.resolve(), repeats=args.repeat, run_name=args.run_name)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(item["status"] != "completed" for item in results):
        parser.exit(1)


if __name__ == "__main__":
    main()

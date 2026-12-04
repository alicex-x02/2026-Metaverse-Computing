"""Deploy saved Reality2Craft results to a local GDMC test world."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

from gdpc.interface import runCommand

from src.experiments.artifacts import load_json, read_yaml, write_json
from src.minecraft.deployment import (
    READ_ERRORS,
    deploy,
    layout,
    open_exhibition,
    verify,
)
from src.minecraft.live import Minecraft, smoke_test

CONFIG = Path("configs/minecraft_exhibition.yml")


@contextmanager
def deployment_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            import fcntl
        except ImportError:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def selected_slots(plan, args):
    return [slot for slot in plan["slots"] if (
        (not args.condition or slot["condition"] == args.condition)
        and (not args.method or slot["method"] == args.method)
        and (not args.agent_version or slot["agent_version"] == args.agent_version)
    )]


def verify_world_identity(world, plan):
    anchor = (plan["anchor"][0], plan["ground_y"], plan["anchor"][1])
    marker = world.sign_text(anchor)
    if not marker or marker[0] != plan["world_marker"] or world.version != plan["version"]:
        raise ValueError("The open Minecraft world does not match the deployment manifest.")


def reports(output, plan, world, args, settings):
    manifest = output / "deployment_manifest.json"
    targets = selected_slots(plan, args)
    if not targets:
        raise ValueError("No saved conditions match the requested filter.")
    results = {}
    previous = output / "comparison_report.json"
    saved_results = load_json(previous)["results"] if previous.is_file() else {}
    overall = {"version": world.version, "bounds": plan["bbox"], "observer": plan["origin_view"],
               "ground_y": plan["ground_y"], "results": saved_results}
    for slot in targets:
        name = slot["slot"]
        try:
            verify_world_identity(world, plan)
            report = verify(world, slot) if args.verify else deploy(world, plan, slot, manifest, settings["batch_size"])
            results[name] = {**slot, **report}
        except (RuntimeError, ValueError, *READ_ERRORS) as error:
            results[name] = {**slot, **slot.get("validation", {}), "verified": False,
                             "status": "interrupted", "error": str(error)}
            raise
        finally:
            if name in results:
                saved_results[name] = results[name]
                write_json(output / f"{name}_validation.json", results[name])
                write_json(previous, overall)
    if any(not result["verified"] for result in results.values()):
        raise RuntimeError("World verification found block differences.")
    return results


def run(args):
    config = read_yaml(args.config)
    if args.condition and args.condition not in config["conditions"]:
        raise ValueError(f"Unknown condition: {args.condition}")
    output = args.output or Path(config["output"])
    off_grid = args.condition and not any(args.condition in row for row in config["rows"])
    if (args.source or off_grid or args.origin) and (not args.origin or not args.output):
        raise ValueError("A standalone build needs --origin X Z and a separate --output directory.")
    if args.origin and not (args.source or args.condition):
        raise ValueError("--origin requires --source or --condition.")
    if args.check_connection or args.smoke:
        world = Minecraft.connect(args.host, config["port"])
        if args.check_connection:
            print(json.dumps({"host": world.host, **world.version}, ensure_ascii=False))
        if args.smoke:
            if not args.live:
                raise ValueError("The smoke test writes blocks and requires --live.")
            output.mkdir(parents=True, exist_ok=True)
            result = smoke_test(world, *config["scratch"])
            write_json(output / "smoke_test.json", result)
            print(json.dumps(result))
        return
    manifest = output / "deployment_manifest.json"
    if args.status:
        print(json.dumps(load_json(manifest), indent=2))
        return
    if args.resume and not manifest.is_file():
        raise ValueError("No saved deployment to resume.")
    planned = layout(config, selection=args.condition, source=args.source, start=args.origin)
    if not selected_slots(planned, args):
        raise ValueError("No saved conditions match the requested filter.")
    if not (args.live or args.verify):
        print(json.dumps({**planned, "mode": "dry_run"}, indent=2))
        return
    world = Minecraft.connect(args.host, config["port"])
    with deployment_lock(output / ".deployment.lock"):
        if args.verify:
            plan = load_json(manifest)
        else:
            plan = open_exhibition(world, planned, manifest)
        results = reports(output, plan, world, args, config)
    if args.visit:
        players = world.command("list")
        print(f"Minecraft players: {players}")
        runCommand("execute as @p[gamemode=!creative] run gamemode creative @s", **world.options)
        world.command("execute if entity @p[gamemode=creative]")
        view = " ".join(map(str, plan["origin_view"]))
        world.command(f"tp @p {view}")
    print(json.dumps({slot: {key: value[key] for key in ("source_blocks", "placed_blocks", "failed_blocks",
                                                       "block_state_match_rate")}
                      for slot, value in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-connection", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Read every building cell in the saved world.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--host", help="Optional local GDMC URL. Overrides GDMC_HOST.")
    parser.add_argument("--origin", type=int, nargs=2, metavar=("X", "Z"))
    parser.add_argument("--source", type=Path, help="A standalone BlockData NPZ or Sponge schematic.")
    parser.add_argument("--condition", help="Select a saved condition such as v3-terra-sam.")
    parser.add_argument("--method", choices=["baseline", "llm", "llm_sam"])
    parser.add_argument("--agent-version", choices=["v1", "v2", "v3"])
    parser.add_argument("--live", action="store_true", help="Write to the open Minecraft test world.")
    parser.add_argument("--resume", action="store_true", help="Resume a saved deployment with --live.")
    parser.add_argument("--dry-run", action="store_true", help="List the plan without world writes (default).")
    parser.add_argument("--visit", action="store_true", help="Switch the local player to Creative and show the layout.")
    args = parser.parse_args()
    if args.live and (args.dry_run or args.verify) or (args.visit or args.resume) and not args.live:
        parser.error("Use --live for writes and --visit, or use --verify/--dry-run for read-only checks.")
    try:
        run(args)
    except (RuntimeError, ValueError, *READ_ERRORS) as error:
        parser.exit(1, f"Deployment stopped: {error}\n")


if __name__ == "__main__":
    main()

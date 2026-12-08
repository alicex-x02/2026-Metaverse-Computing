"""Deploy the pinned M-20 exhibition to an explicitly verified Prism singleplayer save."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter, sleep

import nbtlib
from gdpc.interface import runCommand

from scripts.deploy_minecraft import deployment_lock
from src.experiments.artifacts import load_json, read_yaml, sha256_file, write_json
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.deployment import (
    READ_ERRORS,
    deploy,
    layout,
    open_exhibition,
    verify,
)
from src.minecraft.live import Minecraft

CONFIG = Path("configs/minecraft_m20.yml")
REPORT = Path("outputs/reports/minecraft-live-deployment")
AIR = ("minecraft:air", {})
PATH = "minecraft:light_gray_concrete"
RULES = ("doDaylightCycle", "doWeatherCycle", "doMobSpawning")


def windows_path(path):
    return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()


def identity(saves, expected):
    script = Path("scripts/check_minecraft_world.ps1")
    active = subprocess.run(["powershell.exe", "-NoProfile", "-File", windows_path(script), windows_path(saves)],
                            check=True, capture_output=True, text=True, timeout=15)
    locked = json.loads(active.stdout.lstrip("\ufeff"))
    if len(locked) != 1:
        raise ValueError("Could not identify exactly one locked Prism singleplayer save.")
    folder = saves/locked[0]
    data = nbtlib.load(folder/"level.dat")["Data"]
    name = str(data["LevelName"])
    if name != expected:
        raise ValueError(f"The active world is {name!r}; expected the confirmed exhibition save {expected!r}.")
    generation = data["WorldGenSettings"]
    generator = generation["dimensions"]["minecraft:overworld"]["generator"]
    layers = [[str(layer["block"]), int(layer["height"])] for layer in generator.get("settings", {}).get("layers", [])]
    if (int(data["GameType"]) != 1 or int(data["Difficulty"]) != 0 or not data["allowCommands"]
            or generation["generate_features"] or str(generator["type"]) != "minecraft:flat"
            or layers != [["minecraft:bedrock", 1], ["minecraft:dirt", 2], ["minecraft:grass_block", 1]]):
        raise ValueError("The active save does not have the required Creative, Peaceful, Classic Flat settings.")
    return {"name": name, "save_folder": str(folder), "game_mode": "creative", "difficulty": "peaceful",
            "preset": "Classic Flat", "cheats": True, "generated_structures": False,
            "active_session_lock": True, "layers": layers}


def enclosed(x, z, slot):
    sx, sz = slot["xz"]
    w, _, d = slot["size"]
    return sx <= x < sx+w and sz <= z < sz+d


def build_plan(config):
    plan = layout(config)
    annex = layout({**config, "origin": config["comparison_origin"], "rows": config["comparison_rows"]})
    plan["bounds_xz"] = [[-5, -26], annex["bounds_xz"][1]]
    plan["slots"].extend({**slot, "slot": "annex-"+slot["slot"], "section": "comparison"} for slot in annex["slots"])
    checks = {}
    for i, slot in enumerate(plan["slots"]):
        slot.setdefault("section", "primary")
        source = Path(slot["source"])
        schematic = Path(slot["schematic"])
        data, imported = BlockData.load_npz(source), read_schematic(schematic)
        if ((data.dimensions, data.offset) != (imported.dimensions, imported.offset)
                or data.to_mock_world().blocks != imported.to_mock_world().blocks
                or list(data.dimensions) != slot["size"] or data.coordinates.min(0).tolist() != [0,0,0]):
            raise ValueError(f"Artifact dimensions, origin or states disagree for {slot['condition']}.")
        slot["schematic_sha256"] = sha256_file(schematic)
        slot["label_lines"] = config["labels"][slot["condition"]]
        checks[str(source)] = slot["source_sha256"]
        checks[str(schematic)] = slot["schematic_sha256"]
        x, z = slot["xz"]
        for prior in plan["slots"][:i]:
            px, pz = prior["xz"]
            separation = max(x-px-prior["size"][0], px-x-slot["size"][0],
                             z-pz-prior["size"][2], pz-z-slot["size"][2])
            if separation < 30:
                raise ValueError("Buildings require 30 clear blocks between their bounding boxes.")
    if sum(slot["source_blocks"] for slot in plan["slots"]) > config["max_blocks"]:
        raise ValueError("Combined exhibition exceeds the block cap.")
    full = next(slot for slot in plan["slots"] if slot["condition"] == "v62-full")
    semantic = next(slot for slot in plan["slots"] if slot["condition"] == "v62-semantic")
    if full["source_sha256"] != semantic["source_sha256"]:
        raise ValueError("The two V6.2 labels declare identical outputs, but the files differ.")
    semantic["identical_to"] = full["slot"]
    plan["artifact_hashes"] = checks
    return plan


def camera(position, target):
    dx, dy, dz = (b-a for a,b in zip(position, target, strict=True))
    if dx == dy == dz == 0:
        raise ValueError("A camera and its target must differ.")
    yaw = math.degrees(math.atan2(-dx, dz))
    pitch = math.degrees(math.atan2(-dy, math.hypot(dx, dz)))
    return [*position, round(yaw, 2), round(pitch, 2)]


def views(plan):
    ground = plan["ground_y"]
    result = {"overview": camera((87.5, ground+170, 53.5), (87.5, ground+15, 104.5)),
              "annex-overview": camera((87.5, ground+135, 334.5), (87.5, ground+15, 372.5))}
    for slot in plan["slots"]:
        x, y, z = slot["origin"]
        w, h, d = slot["size"]
        center = (x+w/2, y+h*.48, z+d/2)
        result[slot["condition"]] = camera((x+w+22.5, y+h+18, z-35.5), center)
        if slot["condition"] == "v62-full":
            result["v62-roof"] = camera((x+w+10.5, y+h+4, z-9.5), (x+w*.57, y+h*.44, z+d/2))
            result["v62-tower"] = camera((x-15.5, y+h-1, z-19.5), (x+w*.17, y+h*.70, z+d/2))
            result["v62-brick-wall"] = camera((x+w*.57, y+17, z-19.5), (x+w*.57, y+6, z+5.5))
        if any(all(slot2["bbox"][0][k] <= pose[k] <= slot2["bbox"][1][k] + 1 for k in range(3))
               for pose in result.values() for slot2 in plan["slots"]):
            raise ValueError("A proposed viewing position intersects a structure.")
    result["baseline-v62-comparison"] = camera((31.5, ground+156, 84.5), (87.5, ground+12, 104.5))
    return result


def path_cells(plan):
    y = plan["ground_y"]-1
    end = plan["slots"][-1]["xz"][1]-9
    points = {(x,y,z) for x in range(85,88) for z in range(-15,end+1)}
    points.update((x,y,z) for x in range(78,96) for z in range(-25,-13))
    for slot in plan["slots"]:
        x,z = slot["sign_xz"]
        points.update((px,y,pz) for px in range(min(x,86),max(x,86)+1) for pz in range(z-6,z-3))
        points.update((px,y,pz) for px in range(x-1,x+2) for pz in range(z-5,z))
    if any(enclosed(x,z,slot) for x,_,z in points for slot in plan["slots"]):
        raise ValueError("Presentation path would cross a building footprint.")
    return points


def terrain(world, plan, started):
    points = path_cells(plan)
    wanted = sorted(points)
    written = 0
    y = plan["ground_y"]-1
    pending = []
    for begin in range(-32, max(z for _,_,z in wanted)+1, 24):
        targets = {point for point in points if begin <= point[2] < begin+24}
        if not targets:
            continue
        origin, span = (30,y,begin), (116,1,24)
        observed = world.snapshot(origin, span)
        for point in sorted(targets):
            state = observed.get(point, AIR)[0]
            if state == "minecraft:grass_block":
                pending.append((point, PATH))
            elif state != PATH or not started:
                raise ValueError(f"Existing terrain at {point} may not be replaced ({state}).")
    for index in range(0, len(pending), 512):
        batch = pending[index:index+512]
        results = world.write(batch)
        if len(results) != len(batch) or not all(ok for ok,_ in results):
            raise RuntimeError("A presentation path batch did not complete.")
        written += len(batch)
    for begin in range(-32, max(z for _,_,z in wanted)+1, 24):
        subset = {point for point in points if begin <= point[2] < begin+24}
        if subset:
            values = world.snapshot((30,y,begin),(116,1,24))
            if any(values.get(point, AIR)[0] != PATH for point in subset):
                raise RuntimeError("Presentation path failed read-back.")
    return {"path_blocks": len(points), "new_path_blocks": written, "observation_area_xz": [[78,-25],[95,-14]]}


def command_for(pose, selector="@s"):
    return f"/tp {selector} " + " ".join(str(value) for value in pose)


def load_player_chunks(world, x, y, z, test_point):
    world.command(f"tp @p {x} {y} {z}")
    point = " ".join(map(str, test_point))
    for _ in range(20):
        (_, feedback), = runCommand(f"execute if block {point} minecraft:air", **world.options)
        if feedback.startswith("Test "):
            return
        sleep(.25)
    raise RuntimeError(f"The player did not load chunks around {test_point}.")


def export(plan, results, folder, timing):
    poses = plan["cameras"]
    commands = "\n".join(f"{name}\n{command_for(pose)}" for name,pose in poses.items())
    (folder/"teleport_commands.txt").write_text(commands+"\n", encoding="utf-8")
    write_json(folder/"exhibition_layout.json", {"world": plan["world"], "ground_y": plan["ground_y"],
               "slots": plan["slots"], "cameras": poses, "infrastructure": plan.get("infrastructure")})
    write_json(folder/"world_origins.json", {slot["condition"]: slot["origin"] for slot in plan["slots"]})
    write_json(folder/"placement_results.json", results)
    write_json(folder/"block_verification.json", {key: row.get("validation") for key,row in results.items()})
    write_json(folder/"runtime_report.json", timing)
    total = sum(row.get("validation", {}).get("placed_blocks", 0) for row in results.values())
    text = ["# M-20 Minecraft live deployment", "", f"World **{plan['world']['name']}**.",
            f"Confirmed in-world states: **{total:,}**.", "", "| Condition | Origin | Expected | Verified |",
            "| --- | --- | ---: | ---: |"]
    for key, row in results.items():
        match = row.get("validation", {}).get("placed_blocks", 0)
        text.append(f"| {key} | {row['origin']} | {row['source_blocks']:,} | {match:,} |")
    text.extend(("", "Use commands in teleport_commands.txt and press F2 in Minecraft to capture the current view."))
    (folder/"deployment_summary.md").write_text("\n".join(text)+"\n", encoding="utf-8")


def live(args, config, plan):
    start = perf_counter()
    active = identity(args.saves, args.world_name)
    world = Minecraft.connect(args.host, config["port"], timeout=60)
    if world.version["minecraftVersion"] != "1.19.2" or world.version.get("DataVersion") != 3120:
        raise ValueError("The M-20 archive targets Minecraft Java 1.19.2.")
    with deployment_lock(args.output/".deployment.lock"):
        manifest = args.output/"deployment_manifest.json"
        if manifest.is_file():
            saved = load_json(manifest)
            if saved["world"] != active or saved["artifact_hashes"] != plan["artifact_hashes"]:
                raise ValueError("The saved deployment belongs to a different world or inputs.")
        plan["world"] = active
        plan = open_exhibition(world, plan, manifest)
        ground = plan["ground_y"]
        anchor = (plan["anchor"][0], ground, plan["anchor"][1])
        def guard():
            if (identity(args.saves, args.world_name) != active
                    or (world.sign_text(anchor) or [""])[0] != plan["world_marker"]):
                raise ValueError("The verified exhibition world is no longer active.")
        guard()
        world.command("execute if entity @p[gamemode=creative]")
        for action in ("time set noon", "weather clear"):
            world.command(action)
        for rule in RULES:
            # Minecraft returns the numeric gamerule value; false is a successful zero.
            runCommand(f"gamerule {rule} false", **world.options)
            readback, = runCommand(f"gamerule {rule}", **world.options)
            if not readback[1].rstrip(".").endswith("false"):
                raise RuntimeError(f"Could not confirm {rule}=false: {readback}")
        plan["cameras"] = views(plan)
        write_json(manifest, plan)
        results = {}
        for slot in plan["slots"]:
            guard()
            try:
                load_player_chunks(world, 86.5, ground, slot["xz"][1]-9.5, slot["origin"])
                checked = deploy(world, plan, slot, manifest, config["batch_size"])
                results[slot["condition"]] = {**slot, "validation": checked}
            except (RuntimeError, ValueError, *READ_ERRORS) as error:
                results[slot["condition"]] = {**slot, "error": str(error)}
                export(plan, results, args.output, {"seconds": perf_counter()-start, "phase": "interrupted", "host": world.host})
                raise
        guard()
        started = plan.get("infrastructure_started", False)
        plan["infrastructure_started"] = True
        write_json(manifest, plan)
        plan["infrastructure"] = terrain(world, plan, started)
        for x,z, text in ((142,171,["V6.2 MATERIALS", "Walls: bricks", "Roof: clay", "Base: smooth stone"]),
                          (86,310,["COMPARISON", "Astra / SAM", "V6.2 ablations", "Seem Kirke 64"])):
            load_player_chunks(world, 86.5, ground, z-3.5, (x,ground,z))
            world.write_sign((x,ground,z), text)
        save_result, = runCommand("save-all flush", **world.options)
        plan["save_command"] = {"supported": bool(save_result[0]), "feedback": save_result[1],
                                "fallback": "Minecraft singleplayer pause/autosave" if not save_result[0] else None}
        write_json(manifest, plan)
        for slot in plan["slots"]:
            guard()
            result = verify(world, slot)
            results[slot["condition"]]["validation"] = result
            if not result["verified"]:
                raise RuntimeError(f"Post-save block verification failed for {slot['condition']}.")
        if any(sha256_file(Path(path)) != digest for path,digest in plan["artifact_hashes"].items()):
            raise RuntimeError("An archived experiment artifact changed.")
        write_json(manifest, plan)
        timings = {"seconds": perf_counter()-start, "host": world.host, "version": world.version, "additional_api_usd": 0,
                   "http_write_failures": sum(len(row["transfer"]["write_errors"]) for row in results.values()),
                   "accumulated_building_seconds": sum(row["deployment_seconds"] for row in results.values()),
                   "save_command": plan["save_command"],
                   "buildings": {key: row["deployment_seconds"] for key,row in results.items()}}
        export(plan, results, args.output, timings)
        world.command(command_for(plan["cameras"]["overview"], "@p").lstrip("/"))
        print(json.dumps(timings, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saves", type=Path)
    parser.add_argument("--world-name")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--host")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    config = read_yaml(CONFIG)
    plan = build_plan(config)
    if not args.live:
        print(json.dumps(plan, indent=2))
        return
    if args.saves is None or not args.world_name:
        parser.error("--live requires the Prism saves directory and exact confirmed world name.")
    live(args, config, plan)


if __name__ == "__main__":
    main()

"""Capture native F2 files from the active M-20 Minecraft world on Windows."""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from gdpc.interface import runCommand
from PIL import Image, ImageDraw, ImageOps

from scripts.deploy_m20 import REPORT, command_for, identity, windows_path
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.minecraft.live import Minecraft

SHOT_ORDER = ("overview", "annex-overview", "baseline", "v3-geometry", "v5-luna", "v6-boxes", "v61-full",
              "v62-full", "v62-roof", "v62-brick-wall", "v62-tower", "baseline-v62-comparison")


def press(harness, key):
    subprocess.run(["powershell.exe", "-NoProfile", "-File", windows_path(harness), "-Key", key],
                   check=True, timeout=20)


def native_f2(raw, harness):
    before = set(raw.glob("*.png"))
    press(harness, "F2")
    for _ in range(24):
        fresh = sorted(set(raw.glob("*.png"))-before, key=lambda p: p.stat().st_mtime)
        if len(fresh) == 1:
            try:
                with Image.open(fresh[0]) as image:
                    image.verify()
                return fresh[0]
            except OSError:
                pass
        time.sleep(.25)
    raise RuntimeError("Minecraft did not produce exactly one verifiable F2 PNG.")


def comparison(destination):
    first, second = (destination/f"{name}.png" for name in ("baseline", "v62-full"))
    with Image.open(first) as baseline, Image.open(second) as edited:
        width, height = min(baseline.width, edited.width), min(baseline.height, edited.height)
        side_by_side = Image.new("RGB", (width*2, height+28), "#182029")
        draw = ImageDraw.Draw(side_by_side)
        for offset, label, capture in ((0, "Baseline", baseline), (width, "Agent V6.2 Full", edited)):
            panel = ImageOps.contain(capture, (width, height))
            draw.text((offset+10, 8), label, fill="white")
            side_by_side.paste(panel, (offset+(width-panel.width)//2, 28+(height-panel.height)//2))
        side_by_side.save(destination/"baseline-v62-side-by-side.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--only", nargs="+", help="Camera names from the deployment manifest.")
    parser.add_argument("--hide-hud", action="store_true", help="Toggle a visible HUD off during the capture.")
    args = parser.parse_args()
    plan = load_json(args.output/"deployment_manifest.json")
    names = args.only or SHOT_ORDER
    if unknown := set(names) - plan["cameras"].keys():
        parser.error(f"Unknown cameras: {', '.join(sorted(unknown))}")
    configured = Path(plan["world"]["save_folder"])
    world = Minecraft.connect()
    anchor = (*plan["anchor"][:1], plan["ground_y"], plan["anchor"][1])
    destination = args.output/"screenshots"
    destination.mkdir(exist_ok=True)
    raw = configured.parent.parent/"screenshots"
    capture_index = destination/"capture_index.json"
    captures = load_json(capture_index) if capture_index.is_file() else {}
    harness = Path("scripts/minecraft_f2.ps1")
    def guard():
        if (identity(configured.parent, plan["world"]["name"]) != plan["world"]
                or (world.sign_text(anchor) or [""])[0] != plan["world_marker"]):
            raise ValueError("Wrong active save or exhibition marker.")
    guard()
    (spectator, _), = runCommand("execute if entity @p[gamemode=spectator]", **world.options)
    if not spectator:
        world.command("execute if entity @p[gamemode=creative]")
        world.command("gamemode spectator @p")
    hud_toggled = False
    try:
        if args.hide_hud:
            press(harness, "F1")
            hud_toggled = True
        for name in names:
            guard()
            pose = plan["cameras"][name]
            world.command(command_for(pose, "@p").lstrip("/"))
            time.sleep(7 if name in {"baseline-v62-comparison", "actual-scale", "agent-actual-scale"} else 3)
            screenshot = native_f2(raw, harness)
            target = destination/f"{name}.png"
            shutil.copyfile(screenshot, target)
            captures[name] = {"source": str(screenshot), "file": str(target), "sha256": sha256_file(target),
                              "camera": pose, "method": "Minecraft native F2, offline singleplayer window"}
            write_json(capture_index, captures)
            print(target, flush=True)
        if {"baseline", "v62-full"} <= captures.keys():
            comparison(destination)
    finally:
        guard()
        world.command(command_for(plan["cameras"]["overview"], "@p").lstrip("/"))
        world.command("gamemode creative @p")
        if hud_toggled:
            press(harness, "F1")


if __name__ == "__main__":
    main()

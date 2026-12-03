"""Build local comparison sheets from the completed Seem Kirke pilot artifacts."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.experiments.artifacts import load_json, write_json
from src.geometry.editing_preview import montage, render_sections, render_view
from src.minecraft.block_data import BlockData
from src.minecraft.interior import interior_mask

VIEWS = ("front", "right", "top", "isometric")
NAMES = ("Baseline", "Luna", "Terra", "Sol", "Luna + MobileSAM")


def render_report(runs: list[Path], grounding: Path, output: Path, reference: Path) -> None:
    if len(runs) != len(NAMES):
        raise ValueError("Supply Baseline, Luna, Terra, Sol and Luna + MobileSAM in that order.")
    for run in runs:
        if load_json(run / "status.json")["status"] != "completed":
            raise ValueError(f"Only completed runs can be compared: {run}")
    metrics = [load_json(run / "metrics.json") for run in runs]
    identity = {doc["initial_block_data_sha256"] for doc in metrics}
    if len(identity) != 1:
        raise ValueError("Comparison runs do not share the same immutable initial build.")
    output.mkdir(parents=True, exist_ok=False)
    tiles = output / "tiles"
    tiles.mkdir()
    blocks = [BlockData.load_npz(run / "block_data.npz") for run in runs]
    colors = load_json(runs[0] / "run_config.json")["initial_identity"]["palette"]["rgb"]
    images = {}
    for i, data in enumerate(blocks):
        for view in VIEWS:
            path = tiles / f"{i}_{view}.png"
            render_view(data, view, path, colors)
            images[(i, view)] = path
    for filename, order in (("gpt_model_comparison.png", (0, 1, 2, 3)), ("method_comparison.png", (0, 1, 4))):
        montage([(f"{NAMES[i]} | {view.title()}", images[i, view]) for view in VIEWS for i in order],
                output / filename, len(order), 330, 240)
    comparison = (0, 1, 4)
    details = [("Publisher-rendered reference", reference)]
    for i in comparison:
        detail = tiles / f"appearance_{i}.png"
        with Image.open(images[i, "front"]) as source:
            source.crop((140, 85, 714, 600)).save(detail)
        stats = metrics[i].get("functional_blocks") or {}
        counts = (str(stats.get("valid_door_count", 0)), str(stats.get("valid_window_region_count", 0)),
                  str(stats.get("functional_stairs_count", 0)))
        details.append((f"{NAMES[i]} | Door / pane region / stair {' / '.join(counts)}", detail))
    montage(details, output / "functional_block_comparison.png", 2, 470, 350)
    interiors = []
    for i in comparison:
        path = tiles / f"section_{i}.png"
        render_sections(blocks[i], path, axis=2)
        interiors.append((NAMES[i] + " | Z cross-sections", path))
    prep = interior_mask(blocks[0])
    protected = prep.protected
    section = protected[:, :, protected.shape[2] // 2].T[::-1]
    pic = Image.new("RGB", (510, 380), "#f0f3f8")
    raw = Image.fromarray(np.where(section[..., None], [170, 58, 60], [224, 229, 236]).astype(np.uint8))
    pic.paste(raw.resize((448, 290), Image.Resampling.NEAREST), (31, 36))
    draw = ImageDraw.Draw(pic)
    draw.text((28, 336), f"Protected voxels: {protected.sum()} | Eligible removals: {prep.removal.sum()}",
              fill="#152438")
    draw.text((28, 355), "No confirmed walkable floor or entrance path in this pilot.", fill="#152438")
    mask_panel = tiles / "protected_section.png"
    pic.save(mask_panel)
    montage([*interiors, ("Protected exterior | central Z slice", mask_panel)],
            output / "interior_comparison.png", 2, 465, 350)
    manifest = load_json(grounding / "grounding_manifest.json")
    masks = {}
    for region in manifest["regions"]:
        with np.load(grounding / region["coordinates"], allow_pickle=False) as archive:
            masks[region["label"]] = archive["coordinates"]
    sam_tiles = []
    for view in ("front", "back", "isometric"):
        sam_tiles.append((f"{view.title()} | Registered voxel source", grounding / "renders" / f"{view}.png"))
        for label in masks:
            sam_tiles.append((f"{view.title()} | MobileSAM {label}", grounding / "masks" / f"{view}_{label}.overlay.png"))
    differences = load_json(runs[-1] / "edit_diff.json")
    for view in ("front", "back", "isometric"):
        lifted = tiles / f"lifted_{view}.png"
        render_view(blocks[0], view, lifted, colors, masks=masks)
        sam_tiles.append((f"{view.title()} | Lifted wall and roof", lifted))
    sam_tiles.extend((("Baseline | Before", images[0, "front"]), ("Luna + MobileSAM | After", images[4, "front"]),
                      (f"Final | {len(differences['material_changes'])} material changes", images[4, "isometric"])))
    montage(sam_tiles, output / "sam_grounding_comparison.png", 3, 420, 310)
    write_json(output / "run_index.json", {**dict(zip(NAMES, map(str, runs), strict=True)),
                                          "initial_block_data_sha256": identity.pop(), "grounding": str(grounding)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=5, type=Path, required=True)
    parser.add_argument("--grounding", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render_report(args.runs, args.grounding, args.output, args.reference)


if __name__ == "__main__":
    main()

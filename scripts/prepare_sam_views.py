"""Prepare registered orthographic voxel images and per-pixel visibility maps."""

import argparse
import shutil
from pathlib import Path

from src.experiments.artifacts import load_json, write_json
from src.geometry.editing_preview import VIEWS, render_view
from src.geometry.gaussian_voxelization import sha256_file
from src.minecraft.block_data import BlockData


def prepare(source: Path, output: Path) -> None:
    data = BlockData.load_npz(source / "block_data.npz")
    palette = load_json(source / "conversion_report.json")["palette"]["rgb"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "renders").mkdir()
    (output / "cameras").mkdir()
    shutil.copyfile(source / "coordinate_transform.json", output / "source_coordinate_transform.json")
    views = {}
    for name in VIEWS:
        png = output / "renders" / f"{name}.png"
        render_view(data, name, png, palette)
        camera = png.with_suffix(".projection.json")
        camera.replace(output / "cameras" / camera.name)
        views[name] = {field: str(path.relative_to(output)) for field, path in {
            "image": png, "camera": output / "cameras" / camera.name, "visible_voxels": png.with_suffix(".pixels.npz"),
        }.items()}
    write_json(output / "views.json", {
        "render_type": "registered_orthographic_voxel_view", "projection": "affine, orthographic, +Y up",
        "visibility": "frontmost rendered block-face ID per pixel, 0 = background",
        "initial_block_data_sha256": sha256_file(source / "block_data.npz"),
        "ply_sha256": load_json(source / "provenance.json")["input_ply_sha256"],
        "coordinate_transform_sha256": sha256_file(source / "coordinate_transform.json"),
        "dimensions": list(data.dimensions), "views": views,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()

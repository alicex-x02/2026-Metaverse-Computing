"""Convert a local Gaussian PLY to baseline Minecraft blocks and offline previews."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml
from plyfile import PlyParseError

from scripts.inspect_gaussian_input import (
    ROOT,
    add_input_arguments,
    input_summary,
    load_input,
    plot_points,
)
from src.geometry.editing_preview import montage, render_view
from src.geometry.gaussian_preprocessing import (
    UP_ROTATIONS,
    point_selection,
    resolve_orientation,
)
from src.geometry.gaussian_voxelization import (
    CPU_BACKEND,
    PLAYCANVAS_COMMIT,
    VoxelData,
    cpu_voxelize,
    export_on_gpu,
    gpu_voxelize,
    sha256_file,
)
from src.minecraft.block_data import BlockData, read_schematic, write_schematic
from src.minecraft.color_mapping import map_to_blocks, palette_colors

RESOLUTIONS = (32, 64, 128)
PREVIEWS = {"front": "front", "side": "right", "top": "top", "isometric": "isometric"}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _voxelize(args, path, digest, cloud, selected, options, kwargs) -> tuple[VoxelData, str | None]:
    directory = path.parent / "voxel_export" / f"resolution_{args.resolution}"
    if args.backend != "cpu" and directory.exists():
        try:
            return gpu_voxelize(cloud, selected, directory=directory, source_sha256=digest,
                                roi=options["roi"], **kwargs), None
        except (KeyError, TypeError, ValueError, OSError) as error:
            if args.backend == "gpu":
                raise ValueError(f"GPU export rejected in {directory}: {error}") from error
            reason = f"GPU export rejected: {error}"
    elif args.backend == "gpu":
        raise ValueError(f"Missing GPU export in {directory}. Transfer the server-generated export first.")
    else:
        reason = f"No GPU export in {directory}." if args.backend == "auto" else None
    return cpu_voxelize(cloud, selected, **kwargs), reason


def _verify(data: BlockData, output: Path) -> None:
    expected = data.to_mock_world()
    for restored in (BlockData.load_npz(output / "block_data.npz"), read_schematic(output / "building.schem")):
        if (restored.dimensions != data.dimensions or restored.offset != data.offset
                or restored.to_mock_world().blocks != expected.blocks):
            raise ValueError("Export roundtrip changed Minecraft positions, states or volume metadata.")
    position = next(iter(expected.blocks))
    original = expected.get_block(position)
    edit = "minecraft:bricks" if original != "minecraft:bricks" else "minecraft:stone"
    expected.set_block(position, edit)
    if expected.get_block(position) != edit:
        raise ValueError("Mock World edit verification failed.")


def convert(args: argparse.Namespace, output: Path) -> dict:
    started = perf_counter()
    path, cloud, config, manifest, coordinates = load_input(args)
    digest = sha256_file(path)
    options = {**config["preprocessing"], **config.get("scenes", {}).get(args.scene, {})}
    if args.roi is not None:
        options["roi"] = [args.roi[:3], args.roi[3:]]
    axis, units, axis_source = resolve_orientation(args.up_axis, options, coordinates)
    selected, counts = point_selection(cloud, options)
    offset = tuple(config["minecraft_offset"])
    if (len(offset) != 3 or any(type(value) is not int or not -2**31 <= value < 2**31 - 128
                                for value in offset)):
        raise ValueError("minecraft_offset must be three signed 32-bit integers with room for the build.")
    kwargs = {"up_axis": axis, "units": units, "resolution": args.resolution, "offset": offset,
              "max_voxels": int(config["max_voxels"]), "correspondence": args.correspondence}
    voxels, reason = _voxelize(args, path, digest, cloud, selected, options, kwargs)
    editing = yaml.safe_load((ROOT / config["semantic_config"]).read_text(encoding="utf-8"))
    atlas_path = ROOT / config["objtoschematic_atlas"]
    colors, palette_info = palette_colors(editing["palette"], config["palette_source"], atlas_path)
    if palette_info["atlas_entries"]:
        palette_info["atlas_sha256"] = sha256_file(atlas_path)
    data = map_to_blocks(voxels, colors, config["fallback_block"])
    data.save_npz(output / "block_data.npz")
    write_schematic(data, output / "building.schem")
    voxels.save(output / "voxel_data.npz")
    _verify(data, output)
    _write_json(output / "gaussian_summary.json", input_summary(path, cloud, manifest, coordinates))
    _write_json(output / "coordinate_transform.json", {
        **voxels.transform.metadata(), "axis_source": axis_source, "raw_roi": options["roi"],
        "dimensions": list(voxels.dims),
    })
    provenance = {
        "source": "Gaussian-derived Minecraft blocks", "scene": args.scene,
        "input_kind": "synthetic" if manifest.get("synthetic") is True else "reconstruction input",
        "backend": voxels.backend, "input_ply": str(path), "input_ply_sha256": digest,
        "coordinate_transform": "coordinate_transform.json", "voxel_data": "voxel_data.npz",
        "photo_registration": "unverified", "protection": "exterior occupancy heuristic",
    }
    if voxels.backend != CPU_BACKEND:
        provenance["splat_transform_commit"] = PLAYCANVAS_COMMIT
        export = path.parent / "voxel_export" / f"resolution_{args.resolution}" / "export.json"
        provenance["gpu_export"] = {"path": str(export), "sha256": sha256_file(export)}
    _write_json(output / "provenance.json", provenance)
    plot_points(output / "gaussian_crop_preview.png", [
        ("Whole scene: Gaussian centers", cloud.positions, cloud.rgb),
        ("Selected centers: crop / filters", cloud.positions[selected], cloud.rgb[selected]),
    ], shared_scale=True)
    rgb = voxels.rgb.copy()
    rgb[voxels.support == 0] = [0.55, 0.55, 0.55]
    plot_points(output / "voxel_rgb_preview.png", [("Occupied voxels: approximate color", voxels.coordinates, rgb)])
    images = []
    for label, direction in PREVIEWS.items():
        image = output / f"preview_{label}.png"
        render_view(data, direction, image, colors)
        images.append((label.title(), image))
    montage(images, output / "multiview_preview.png", 2, 440, 330)
    report = {
        "requested_backend": args.backend, "backend": voxels.backend, "backend_selection_note": reason,
        "requested_resolution": args.resolution, "dimensions": list(voxels.dims),
        "occupied_voxels": len(voxels.coordinates), "voxel_pitch": voxels.transform.pitch,
        "preprocessing": {"selection": counts, "settings": options,
                          "whole_scene": options["roi"] is None, "gpu_filters_apply_to_colors_only": True},
        "material_distribution": data.material_distribution(), "palette": {**palette_info, "rgb": colors},
        "unmatched_color_voxels": int((voxels.support == 0).sum()), "fallback_block": config["fallback_block"],
        "checks": {"npz_roundtrip": True, "schematic_roundtrip": True, "mock_world_query_and_edit": True},
        "preview_type": "Offline center/voxel plots and block projections",
        "limitations": ["SH DC is an approximation independent of viewing direction.",
                        "GPU color matches use source Gaussian centers in the same occupied cell.",
                        "CPU occupancy uses Gaussian centers only."],
        "seconds": round(perf_counter() - started, 3),
    }
    _write_json(output / "conversion_report.json", report)
    return report


def _run_gpu_export(parser: argparse.ArgumentParser, args) -> None:
    if args.gpu_pitch is None:
        parser.error("--export-on-gpu requires --gpu-pitch in raw scene units.")
    directory = (args.input_dir or ROOT / "data/reconstruction/incoming" / args.scene).resolve()
    source = directory / "point_cloud.ply"
    if not source.is_file():
        raise ValueError(f"Missing input PLY. Copy point_cloud.ply to {source}")
    target = directory / "voxel_export" / f"resolution_{args.resolution}"
    export_on_gpu(args.export_on_gpu, source, target, args.resolution, args.gpu_pitch, args.gpu_opacity, args.gpu_index)
    print(f"Saved GPU export: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=64)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--up-axis", choices=UP_ROTATIONS)
    parser.add_argument("--roi", nargs=6, type=float, metavar="XYZ",
                        help="Raw coordinates: min_x min_y min_z max_x max_y max_z.")
    parser.add_argument("--output", type=Path, help="New directory for conversion artifacts.")
    parser.add_argument("--correspondence", action="store_true", help="Include source-row to occupied-cell mapping.")
    parser.add_argument("--export-on-gpu", metavar="EXECUTABLE",
                        help="Explicitly run SplatTransform on a GPU host and write only the server export.")
    parser.add_argument("--gpu-pitch", type=float)
    parser.add_argument("--gpu-opacity", type=float, default=0.1)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    destination = args.output or ROOT / "outputs/gaussian_conversion" / args.scene / f"resolution_{args.resolution}"
    try:
        if args.export_on_gpu:
            _run_gpu_export(parser, args)
            return
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}. Choose a new --output.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / "result"
            staged.mkdir()
            report = convert(args, staged)
            lock = destination.with_name(destination.name + ".publishing")
            lock.touch(exist_ok=False)
            try:
                if destination.exists():
                    raise FileExistsError(f"Output already exists: {destination}. Choose a new --output.")
                staged.rename(destination)
            finally:
                lock.unlink()
        print(f"Saved {destination} ({report['backend']}, {report['occupied_voxels']} blocks)")
        if report["backend_selection_note"]:
            print(report["backend_selection_note"])
    except (OSError, TypeError, ValueError, PlyParseError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

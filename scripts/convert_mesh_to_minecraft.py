"""Run the pinned ObjToSchematic engine and verify its outputs in Python."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import trimesh
import yaml

# Support direct execution from scripts/ as well as normal project imports.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_meshes import MESHES, ROOT, inspect_obj
from src.geometry.mesh_preview import mesh_preview, voxel_preview
from src.minecraft.block_data import BlockData, read_schematic, split_block_state


def setup_upstream(settings: dict) -> tuple[Path, str]:
    tool = ROOT / settings["directory"]
    node = shutil.which("node")
    major = settings["node_major"]
    if node is None or not subprocess.check_output([node, "--version"], text=True).startswith(f"v{major}."):
        raise RuntimeError(f"Run with Linux Node.js {major} in the reality2craft Conda environment.")
    if not tool.exists():
        subprocess.run(["git", "init", str(tool)], check=True)
        subprocess.run(["git", "-C", str(tool), "remote", "add", "origin", settings["repository"]], check=True)
        subprocess.run(["git", "-C", str(tool), "fetch", "--depth", "1", "origin", settings["revision"]], check=True)
        subprocess.run(["git", "-C", str(tool), "checkout", "--detach", settings["revision"]], check=True)
    revision = subprocess.check_output(["git", "-C", str(tool), "rev-parse", "HEAD"], text=True).strip()
    if revision != settings["revision"]:
        raise RuntimeError(f"Unexpected upstream revision in {tool}: {revision}")
    if not (tool / "node_modules/ts-node/package.json").is_file():
        subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd=tool, check=True)
    return tool, node


def crop_mesh(mesh: trimesh.Trimesh, boxes: list) -> trimesh.Trimesh:
    if not boxes:
        return mesh.copy()
    # Crop with existing mesh slicing. Preserve intersecting triangles at the boundaries.
    pieces = []
    for lower, upper in boxes:
        piece = mesh
        for axis, (low, high) in enumerate(zip(lower, upper, strict=True)):
            direction = np.eye(3)[axis]
            piece = piece.slice_plane(direction * low, direction)
            piece = piece.slice_plane(direction * high, -direction)
        pieces.append(piece)
    return trimesh.util.concatenate(pieces)


def run_converter(tool: Path, node: str, source: Path, schematic: Path, settings: Path, resolution: int) -> dict:
    metrics = schematic.with_suffix(".metrics.json")
    timing = schematic.with_suffix(".time.txt")
    log = schematic.with_suffix(".log")
    command = ["/usr/bin/time", "-f", "%e %M", "-o", str(timing), node, "--max-old-space-size=4096",
               str(ROOT / "scripts/run_objtoschematic.cjs"), str(tool), str(source), str(schematic),
               str(metrics), str(resolution), str(settings)]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode or not schematic.is_file():
        raise RuntimeError(f"ObjToSchematic exited with {result.returncode}: "
                           + log.read_text(encoding="utf-8", errors="replace")[-5000:])
    elapsed, memory = timing.read_text(encoding="ascii").split()
    return {**json.loads(metrics.read_text(encoding="utf-8")),
            "wall_seconds": float(elapsed), "peak_rss_kib": int(memory)}


def verify_edit(schematic_data: BlockData, npz_path: Path) -> dict:
    schematic_data.save_npz(npz_path)
    volume = BlockData.load_npz(npz_path)
    world = volume.to_mock_world()
    original = world.blocks.copy()
    if original != schematic_data.to_mock_world().blocks or not original:
        raise ValueError("NPZ round-trip disagrees with the original schematic")
    position = next(iter(original))
    state = "minecraft:oak_log[axis=y]"
    world.set_block(position, state)
    edited = BlockData.from_mock_world(world, volume.dimensions, volume.offset).to_mock_world()
    if split_block_state(edited.get_block(position)) != ("minecraft:oak_log", {"axis": "y"}):
        raise ValueError("Mock World round-trip discarded the edited block state")
    return {"position": position, "original": original[position], "edited": state, "verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/conversion.yml")
    parser.add_argument("--scene", choices=MESHES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    slug = args.scene or config["scene"]
    scene_config = config["scenes"][slug]
    source = ROOT / "data/meshes/funes" / slug / MESHES[slug][0]
    destination = (args.output_dir or ROOT / "outputs/mesh_conversion" / slug).resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists, choose another --output-dir: {destination}")
    source_info = inspect_obj(source)
    tool, node = setup_upstream(config["upstream"])
    started = perf_counter()
    original = trimesh.load_mesh(source, process=False, skip_materials=True, group_material=False)
    boxes = scene_config.get("crop_boxes", [])
    cropped = crop_mesh(original, boxes)
    if not len(cropped.faces):
        raise ValueError("Crop removed the entire mesh")
    cropped.merge_vertices(merge_tex=True, merge_norm=True)
    crop_seconds = perf_counter() - started
    label = slug.replace("-", " ").title()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{slug}-") as stage, TemporaryDirectory() as scratch:
        output, work = Path(stage) / "result", Path(scratch)
        output.mkdir()
        prepared = work / "prepared.obj"
        prepared.write_text(trimesh.exchange.obj.export_obj(
            cropped, include_normals=False, include_color=False, include_texture=False, digits=8,
        ), encoding="utf-8")
        settings = work / "settings.json"
        settings.write_text(json.dumps({name: config[name] for name in (
            "voxeliser", "block_palette", "rotation_degrees",
        )}), encoding="utf-8")
        mesh_preview(original, cropped, output / "original_mesh_preview.png", label)
        results = {}
        for resolution in config["resolutions"]:
            print(f"Converting {slug} at {resolution} blocks", flush=True)
            schematic = output / f"building_{resolution}.schem"
            metrics = run_converter(tool, node, prepared, schematic, settings, resolution)
            blocks = read_schematic(schematic)
            if not len(blocks.coordinates):
                raise ValueError(f"Schematic is empty: {schematic}")
            voxel_preview(blocks, output / f"voxel_preview_{resolution}.png", label, resolution)
            results[resolution] = {**metrics, "dimensions_xyz": blocks.dimensions,
                                   "block_count": len(blocks.coordinates),
                                   "material_distribution": blocks.material_distribution()}
        chosen = output / f"building_{config['default_resolution']}.schem"
        shutil.copyfile(chosen, output / "building.schem")
        round_trip = verify_edit(read_schematic(chosen), output / "block_data.npz")
        report = {
            "scene": slug, "source": source_info, "upstream": config["upstream"],
            "source_up_axis": scene_config["source_up_axis"], "rotation_degrees": config["rotation_degrees"],
            "crop_boxes_xyz": boxes, "cropped_bounds_xyz": cropped.bounds.tolist(),
            "cropped_vertices": len(cropped.vertices), "cropped_triangles": len(cropped.faces),
            "prepare_mesh_seconds": crop_seconds, "voxeliser": config["voxeliser"],
            "material_mode": "geometry_only_neutral_palette", "block_palette": config["block_palette"],
            "default_resolution": config["default_resolution"], "runs": results,
            "mock_world_edit": round_trip, "preview": "offline_cpu_geometry",
        }
        (output / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()

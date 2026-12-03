"""Fingerprint Gaussian inputs and publish reusable initial artifact bundles."""

import hashlib
import json
import shutil
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import yaml

from scripts.convert_gaussian_to_minecraft import convert
from scripts.inspect_gaussian_input import read_json
from src.experiments.registry import ROOT, read_yaml
from src.experiments.schemas import Scene
from src.geometry.gaussian_preprocessing import resolve_orientation
from src.geometry.gaussian_voxelization import CPU_BACKEND, sha256_file
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.color_mapping import palette_colors

INITIAL_FILES = ("block_data.npz", "building.schem", "coordinate_transform.json", "conversion_report.json",
                 "provenance.json")
CONVERTER_FILES = (
    "scripts/convert_gaussian_to_minecraft.py", "scripts/inspect_gaussian_input.py",
    "src/geometry/gaussian_loader.py", "src/geometry/gaussian_preprocessing.py",
    "src/geometry/gaussian_voxelization.py", "src/minecraft/color_mapping.py",
    "src/minecraft/block_data.py", "src/minecraft/mock_world.py",
)


def write_json(path: Path, value: object) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload + "\n")
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def object_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def converter_version() -> str:
    return object_hash({path: hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                        for path in CONVERTER_FILES})


@dataclass
class InitialPlan:
    scene: Scene
    config: dict
    coordinates: dict
    spec: dict
    colors: dict

    @property
    def fingerprint(self) -> str:
        return object_hash(self.spec)


def _palette(root: Path, config: dict) -> tuple[dict, dict]:
    atlas = root / config["objtoschematic_atlas"]
    allowed = read_yaml(root / config["semantic_config"])["palette"]
    colors, info = palette_colors(allowed, config["palette_source"], atlas)
    info.pop("atlas_path", None)
    if info["atlas_entries"]:
        info["atlas_sha256"] = sha256_file(atlas)
    return colors, info


def initial_plan(root: Path, scene: Scene, config_path: Path, resolution: int) -> InitialPlan:
    config = read_yaml(root / config_path)
    opts = {**config["preprocessing"], **config.get("scenes", {}).get(scene.scene_id, {})}
    coord_file = root / scene.coordinate_system if scene.coordinate_system else scene.input_ply.with_name("coordinate_system.json")
    coordinates = read_json(coord_file) if coord_file.is_file() else {}
    axis, units, _ = resolve_orientation(scene.up_axis, opts, coordinates)
    roi = scene.roi if scene.roi is not None else opts["roi"]
    if roi is not None:
        roi = [list(point) for point in roi]
        if any(minimum >= maximum for minimum, maximum in zip(*roi, strict=True)):
            raise ValueError("Scene ROI minima must be less than maxima.")
    colors, palette = _palette(root, config)
    spec = {
        "schema_version": 1, "ply_sha256": sha256_file(scene.input_ply), "resolution": resolution,
        "backend": CPU_BACKEND, "up_axis": axis, "units": units, "roi": roi,
        "voxelization": {"min_alpha": opts["min_alpha"], "max_scale": opts["max_scale"],
                         "offset": config["minecraft_offset"], "max_voxels": config["max_voxels"],
                         "fallback_block": config["fallback_block"]},
        "palette": {**palette, "rgb": colors, "sha256": object_hash(colors)},
        "converter_version": converter_version(),
    }
    return InitialPlan(scene, config, coordinates, spec, colors)


def block_equivalent(a: BlockData, b: BlockData) -> bool:
    return (a.dimensions == b.dimensions and a.offset == b.offset
            and a.to_mock_world().blocks == b.to_mock_world().blocks)


def _validate_bundle(directory: Path, plan: InitialPlan) -> dict:
    manifest = load_json(directory / "input_manifest.json")
    if (manifest["input_fingerprint"] != plan.fingerprint or manifest["identity"] != plan.spec
            or set(manifest["artifacts_sha256"]) != set(INITIAL_FILES)):
        raise ValueError(f"Initial cache identity mismatch: {directory}")
    if any(sha256_file(directory / name) != digest for name, digest in manifest["artifacts_sha256"].items()):
        raise ValueError(f"Initial cache file checksum mismatch: {directory}")
    if manifest["initial_block_data_sha256"] != manifest["artifacts_sha256"]["block_data.npz"]:
        raise ValueError(f"Initial BlockData hash disagrees with cache bundle: {directory}")
    return manifest


def _matches_conversion(directory: Path, plan: InitialPlan) -> bool:
    identity = plan.spec
    report = load_json(directory / "conversion_report.json")
    provenance = load_json(directory / "provenance.json")
    transform = load_json(directory / "coordinate_transform.json")
    region = report["preprocessing"]["settings"]
    return (
        report["backend"] == provenance["backend"] == identity["backend"]
        and provenance["input_ply_sha256"] == identity["ply_sha256"]
        and report["requested_resolution"] == identity["resolution"]
        and (transform["raw_roi"], transform["up_axis"], transform["units"], transform["minecraft_offset"])
        == (identity["roi"], identity["up_axis"], identity["units"], identity["voxelization"]["offset"])
        and (region["min_alpha"], region["max_scale"], report["fallback_block"])
        == tuple(identity["voxelization"][key] for key in ("min_alpha", "max_scale", "fallback_block"))
        and {k: v for k, v in report["palette"].items() if k != "atlas_path"}
        == {k: v for k, v in identity["palette"].items() if k != "sha256"}
    )


def _legacy_source(root: Path, plan: InitialPlan, legacy: dict) -> Path | None:
    entry = legacy.get(str(plan.spec["resolution"]))
    if not entry or entry["fingerprint"] != plan.fingerprint or set(entry["sha256"]) != set(INITIAL_FILES):
        return None
    directory = root / entry["directory"]
    if all((directory / name).is_file() and sha256_file(directory / name) == digest
           for name, digest in entry["sha256"].items()) and _matches_conversion(directory, plan):
        return directory
    return None


def _generate(root: Path, plan: InitialPlan, temporary: Path, draft: Path) -> None:
    scene, spec = plan.scene, plan.spec
    config = {**plan.config, "semantic_config": str((root / plan.config["semantic_config"]).resolve()),
              "objtoschematic_atlas": str((root / plan.config["objtoschematic_atlas"]).resolve())}
    config_path = temporary / "conversion.yml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    ply = scene.input_ply
    source = temporary / "input"
    source.mkdir()
    staged_ply = source / "point_cloud.ply"
    # The existing converter reads a standard bundle. Link the read-only input when possible.
    try:
        staged_ply.hardlink_to(ply)
    except OSError:
        shutil.copyfile(ply, staged_ply)
    if (metadata := ply.with_name("manifest.json")).is_file():
        shutil.copyfile(metadata, source / "manifest.json")
    write_json(source / "coordinate_system.json", {**plan.coordinates, "units": spec["units"]})
    roi = None if spec["roi"] is None else spec["roi"][0] + spec["roi"][1]
    args = Namespace(scene=scene.scene_id, input_dir=source, config=config_path, up_axis=spec["up_axis"],
                     roi=roi, backend="cpu", resolution=spec["resolution"], correspondence=False)
    convert(args, draft)
    for name in ("provenance.json", "gaussian_summary.json"):
        path = draft / name
        write_json(path, {**load_json(path), "input_ply": str(ply)})


def ensure_initial(root: Path, output: Path, plan: InitialPlan, legacy: dict) -> tuple[Path, dict, str]:
    # The experiment runner operates under WSL. flock releases on process exit, including failure.
    from fcntl import LOCK_EX, flock

    cache = output / "_initial"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / plan.fingerprint
    with (cache / f"{plan.fingerprint}.lock").open("ab") as lock:
        flock(lock.fileno(), LOCK_EX)
        if target.exists():
            return target, _validate_bundle(target, plan), "cache"
        with TemporaryDirectory(dir=cache) as staging:
            stage = Path(staging)
            draft = stage / "bundle"
            draft.mkdir()
            existing = _legacy_source(root, plan, legacy)
            if existing:
                for name in INITIAL_FILES:
                    shutil.copyfile(existing / name, draft / name)
                origin = {"kind": "existing_conversion", "path": str(existing.resolve())}
            else:
                _generate(root, plan, stage, draft)
                origin = {"kind": "converted"}
            if sha256_file(plan.scene.input_ply) != plan.spec["ply_sha256"] or not _matches_conversion(draft, plan):
                raise ValueError("Gaussian input or conversion settings changed during initial artifact creation.")
            data = BlockData.load_npz(draft / "block_data.npz")
            if not block_equivalent(data, read_schematic(draft / "building.schem")):
                raise ValueError("Initial NPZ and schematic disagree.")
            hashes = {name: sha256_file(draft / name) for name in INITIAL_FILES}
            manifest = {
                "input_fingerprint": plan.fingerprint, "identity": plan.spec,
                "input_ply": str(plan.scene.input_ply), "initial_block_data_sha256": hashes["block_data.npz"],
                "coordinate_transform": load_json(draft / "coordinate_transform.json"),
                "artifacts_sha256": hashes, "origin": origin,
            }
            write_json(draft / "input_manifest.json", manifest)
            draft.rename(target)
    return target, manifest, origin["kind"]

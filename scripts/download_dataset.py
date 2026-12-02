"""Download, verify, and prepare the three FUNES pinhole_1600 scenes."""

import argparse
import hashlib
import json
import stat
import struct
from collections import Counter
from pathlib import Path, PurePosixPath
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
REPO = "FUNESWORLD/open-3d-architecture-dataset"
REVISION = "e5c6cbfc2a4e53daf52433e13db0043ccde3bf09"
SCENES = ("detroit-observatory", "haines-shoe-house", "gyeongju-tower")
# The median Haines viewpoint frames the parking lot. Use a facade view as its cover.
PREVIEW_COVERS = {"haines-shoe-house": "DJI_20241211032513_0254_D.JPG"}
CHECKSUMS = "metadata/SHA256SUMS.txt"
METADATA = "metadata/scenes.json"


def download(relative_path: str, raw_dir: Path, offline: bool) -> Path:
    target = raw_dir / relative_path
    if target.is_file():
        return target
    if target.exists():
        raise ValueError(f"Expected a file at {target}")
    if offline:
        raise FileNotFoundError(target)
    return Path(hf_hub_download(
        REPO, relative_path, repo_type="dataset", revision=REVISION,
        local_dir=raw_dir, token=False, etag_timeout=30,
    ))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zipped:
        files = {}
        seen = set()
        for entry in zipped.infolist():
            path = PurePosixPath(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                    or ":" in entry.filename or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError(f"Unsafe ZIP entry in {archive.name}: {entry.filename}")
            if entry.is_dir():
                continue
            name = entry.filename.casefold()
            if name in seen:
                raise ValueError(f"Duplicate ZIP entry in {archive.name}: {entry.filename}")
            seen.add(name)
            files[path] = entry

        nested = any(path.parts == (destination.name, "transforms.json") for path in files)
        if nested and any(path.parts[0] != destination.name for path in files):
            raise ValueError(f"Unexpected top-level files in {archive.name}")
        relative_files = {
            Path(*path.parts[int(nested):]): entry for path, entry in files.items()
        }
        if destination.exists():
            for relative, entry in relative_files.items():
                existing = destination / relative
                if not existing.is_file() or existing.stat().st_size != entry.file_size:
                    raise ValueError(f"Existing extraction differs from the ZIP at {existing}")
            return

        with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as work:
            staged = Path(work) / destination.name
            staged.mkdir()
            for relative, entry in relative_files.items():
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(entry) as source, target.open("xb") as output:
                    copyfileobj(source, output, length=1024 * 1024)
            staged.rename(destination)


def read_cameras(path: Path) -> dict:
    cameras = {}
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", stream.read(24))
            if model_id != 1:
                raise ValueError(f"Camera {camera_id} is not COLMAP PINHOLE (model ID {model_id})")
            params = struct.unpack("<4d", stream.read(32))
            if not np.isfinite(params).all() or min(params[:2]) <= 0:
                raise ValueError(f"Invalid PINHOLE intrinsics for camera {camera_id}")
            cameras[camera_id] = (width, height, *params)
        if stream.read(1) or len(cameras) != count or not cameras:
            raise ValueError(f"Invalid PINHOLE camera table in {path}")
    return cameras


def read_registered_images(path: Path) -> dict[str, tuple[int, np.ndarray]]:
    registered = {}
    with path.open("rb") as stream:
        count, = struct.unpack("<Q", stream.read(8))
        for _ in range(count):
            _, *pose, camera_id = struct.unpack("<i7di", stream.read(64))
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[:4]), 1):
                raise ValueError(f"Invalid COLMAP pose in {path}")
            name = bytearray()
            while (character := stream.read(1)) != b"\0":
                if not character:
                    raise ValueError(f"Unterminated image name in {path}")
                name.extend(character)
            rotation = Rotation.from_quat(pose[:4], scalar_first=True).as_matrix().T
            camera_to_world = np.eye(4)
            camera_to_world[:3, 3] = -rotation @ pose[4:]
            camera_to_world[:3, :3] = rotation * [1, -1, -1]
            registered[name.decode("utf-8")] = camera_id, camera_to_world
            points, = struct.unpack("<Q", stream.read(8))
            stream.seek(24 * points, 1)
        if stream.tell() != path.stat().st_size or len(registered) != count:
            raise ValueError(f"Invalid registered image table in {path}")
    return registered


def image_name(value: str) -> str:
    path = PurePosixPath(value)
    if len(path.parts) == 1 or (len(path.parts) == 2 and path.parts[0] == "images"):
        return path.name
    raise ValueError(f"Unexpected image reference: {value}")


def inspect_scene(scene: Path, metadata: dict) -> tuple[dict, dict[str, np.ndarray]]:
    sparse = scene / "sparse/0"
    cameras = read_cameras(sparse / "cameras.bin")
    registered = read_registered_images(sparse / "images.bin")
    with (sparse / "points3D.bin").open("rb") as points_file:
        point_count, = struct.unpack("<Q", points_file.read(8))
    if not point_count or PlyData.read(scene / "sparse_pc.ply")["vertex"].count != point_count:
        raise ValueError(f"PLY and COLMAP sparse point counts disagree in {scene}")

    images = sorted(path.name for path in (scene / "images").iterdir()
                    if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg"))
    if set(images) != set(registered):
        raise ValueError(f"JPEG and COLMAP filenames differ in {scene}")
    transforms = json.loads((scene / "transforms.json").read_text(encoding="utf-8"))
    if transforms.get("ply_file_path") != "sparse_pc.ply":
        raise ValueError(f"Unexpected PLY reference in {scene / 'transforms.json'}")
    frames = {image_name(frame["file_path"]): frame for frame in transforms["frames"]}
    if set(images) != set(frames) or len(frames) != len(transforms["frames"]):
        raise ValueError(f"JPEG and transforms.json frames differ in {scene}")

    sizes = Counter()
    positions = {}
    for name in images:
        with Image.open(scene / "images" / name) as image:
            dimensions = image.size
            if image.format != "JPEG" or max(dimensions) > 1600 or image.getexif().get(0x0112, 1) != 1:
                raise ValueError(f"Unexpected JPEG format, size, or EXIF orientation: {name}")
            image.verify()
        camera_id, expected_matrix = registered[name]
        width, height, *params = cameras[camera_id]
        frame = frames[name]
        matrix = np.asarray(frame["transform_matrix"], dtype=float)
        intrinsics = [frame.get(key, transforms.get(key)) for key in ("fl_x", "fl_y", "cx", "cy")]
        if matrix.shape != (4, 4) or not np.allclose(matrix, expected_matrix):
            raise ValueError(f"OpenGL camera-to-world matrix disagrees with COLMAP pose: {name}")
        if (dimensions != (width, height)
                or dimensions != tuple(frame.get(key, transforms.get(key)) for key in ("w", "h"))
                or not np.allclose(intrinsics, params)):
            raise ValueError(f"Image, COLMAP, and JSON intrinsics disagree: {name}")
        positions[name] = matrix[:3, 3]
        sizes[f"{width}x{height}"] += 1

    train, test = [], []
    for key, split, expected in (("train", train, metadata["trainCount"]),
                                 ("test", test, metadata["testCount"])):
        split.extend(image_name(line) for line in (scene / f"splits/{key}.txt")
                     .read_text(encoding="utf-8").splitlines() if line.strip())
        json_split = [image_name(name) for name in transforms[f"{key}_filenames"]]
        if split != json_split or len(split) != expected:
            raise ValueError(f"Disagreement in {key} split: {scene}")
    if (test != images[::8] or train != [name for i, name in enumerate(images) if i % 8]
            or len(images) != metadata["trainCount"] + metadata["testCount"]):
        raise ValueError(f"Splits do not cover lexicographically sorted JPEGs with llffhold=8: {scene}")
    if [image_name(name) for name in transforms["val_filenames"]] != test:
        raise ValueError(f"Validation and test lists differ: {scene}")
    manifest = json.loads((scene / "splits/llffhold8_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("llffhold") != 8
            or [image_name(name) for name in manifest["train_images"]] != train
            or [image_name(name) for name in manifest["test_images"]] != test):
        raise ValueError(f"Split manifest disagrees with split files: {scene}")
    return {
        "photos": len(images), "resolutions": dict(sizes), "cameras": len(cameras),
        "camera_model": "PINHOLE", "sparse_points": point_count,
        "train": len(train), "test": len(test), "val": len(test),
        "extracted_bytes": sum(path.stat().st_size for path in scene.rglob("*") if path.is_file()),
    }, positions


def write_previews(scene: Path, destination: Path, positions: dict[str, np.ndarray]) -> list[str]:
    names = sorted(positions)
    centers = np.array([positions[name] for name in names])
    # Start near the median camera position, then spread the selections across viewpoints.
    index = int(np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)))
    distance = np.full(len(names), np.inf)
    destination.mkdir(parents=True, exist_ok=True)
    chosen = []
    for number in range(1, 7):
        name = names[index]
        if number == 1:
            name = PREVIEW_COVERS.get(scene.name, name)
        source = scene / "images" / name
        preview = destination / f"{number:02d}_{name}"
        if preview.exists():
            if sha256(preview) != sha256(source):
                raise ValueError(f"Existing preview differs from the original: {preview}")
        else:
            copyfile(source, preview)
        chosen.append(preview.name)
        distance = np.minimum(distance, np.linalg.norm(centers - centers[index], axis=1))
        distance[index] = -1
        index = int(np.argmax(distance))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use only already downloaded files")
    parser.add_argument("--scene", choices=SCENES, action="append", help="prepare only this scene; repeat as needed")
    args = parser.parse_args()
    raw = ROOT / "data/raw/funes"
    scenes = dict.fromkeys(args.scene or SCENES)
    selected = [f"pinhole_1600/{scene}.zip" for scene in scenes]
    if not args.offline:
        official = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION, token=False)
        if missing := {*selected, CHECKSUMS, METADATA} - set(official):
            raise ValueError(f"Files missing at official revision {REVISION}: {sorted(missing)}")
    hashes = {
        path: digest for line in download(CHECKSUMS, raw, args.offline)
        .read_text(encoding="utf-8").splitlines() if line.strip()
        for digest, path in [line.split(maxsplit=1)]
    }
    catalog = {
        row["entitySlug"]: row for row in json.loads(download(METADATA, raw, args.offline)
                                                   .read_text(encoding="utf-8"))
    }
    for slug, relative in zip(scenes, selected, strict=True):
        row = catalog[slug]
        if relative != row["hfPinholePath"] or hashes[relative] != row["pinholeSha256"]:
            raise ValueError(f"Official metadata disagrees for {relative}")
        print(f"Preparing {relative}", flush=True)
        archive = download(relative, raw, args.offline)
        archive_size = archive.stat().st_size
        if archive_size != row["pinholeSizeBytes"] or sha256(archive) != hashes[relative]:
            raise ValueError(f"Size or official SHA-256 mismatch. Preserved {archive} for inspection.")
        destination = ROOT / "data/images/funes" / slug
        unpack(archive, destination)
        summary, positions = inspect_scene(destination, row)
        previews = write_previews(destination, ROOT / "outputs/dataset_preview" / slug, positions)
        print(json.dumps({
            "scene": slug, "zip_bytes": archive_size, "sha256": hashes[relative],
            **summary, "previews": previews,
        }), flush=True)


if __name__ == "__main__":
    main()

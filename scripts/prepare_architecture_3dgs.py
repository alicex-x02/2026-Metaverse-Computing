"""Acquire public, downloadable SuperSplat scene assets and decode them with the pinned CPU CLI."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests
from PIL import Image
from plyfile import PlyData
from scipy.special import expit

from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json

SCENES = {"spandet-kirke": "0b889e24", "house-low-density": "db2c9baa",
          "museum-school-house": "86b6032e", "exterior-capture-house": "40e6e2ba"}
VERSION = "3.13.1"
ATTRIBUTES = ("x", "y", "z", "opacity", *(f"f_dc_{i}" for i in range(3)),
              *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4)))


def get(url):
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    return response


def allowed_relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or urlsplit(value).scheme or "\\" in value:
        raise ValueError(f"Invalid published asset path: {value}")
    return path


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
        temporary.replace(target)
    return {"url": url, "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def lod_files(node):
    level = node.get("lods", {}).get("0")
    if level is not None:
        yield level["file"], level["count"]
    for child in node.get("children", ()):
        yield from lod_files(child)


def lod_zero_manifest(meta, selected, count):
    slots = {old: new for new, old in enumerate(selected)}

    def prune(node):
        children = [child for old in node.get("children", ()) if (child := prune(old))]
        level = node.get("lods", {}).get("0")
        result = {key: value for key, value in node.items() if key not in {"lods", "children"}}
        if children:
            result["children"] = children
        if level is not None:
            result["lods"] = {"0": {**level, "file": slots[level["file"]]}}
        return result if children or level is not None else None

    return {**meta, "lodLevels": 1, "count": count, "counts": [count], "environment": None,
            "filenames": [meta["filenames"][i] for i in selected], "tree": prune(meta["tree"])}


def scene_metadata(identifier):
    url = f"https://superspl.at/scene/{identifier}"
    page = get(url).text
    title = re.search(r'<meta property="og:title" content="([^"]+)"', page)
    poster = re.search(r'<meta property="og:image" content="([^"]+)"', page)
    license_link = re.search(r'<link rel="license" href="([^"]+)"', page)
    author = re.search(r'data-testid="view-user-link" href="/user/([^"/]+)"', page)
    if not author:
        author = re.search(r'"username","([^"]+)"', page)
    if not (title and poster and license_link and re.search(r'>\s*Download\s*<', page)):
        raise ValueError("Publisher page does not expose download, attribution/license or preview metadata.")
    viewer = f"https://superspl.at/s?id={identifier}"
    structures = [json.loads(body) for body in
                  re.findall(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', get(viewer).text, re.DOTALL)]
    config = next(item for item in structures if item.get("contentUrl"))
    asset = config["contentUrl"]
    if urlsplit(asset).scheme != "https" or urlsplit(asset).hostname != "d28zzqy0iyovbz.cloudfront.net":
        raise ValueError("Unexpected SuperSplat asset host.")
    return {"source_url": url, "viewer_url": viewer, "asset_url": asset, "title": title[1].removesuffix(" - SuperSplat"),
            "reference_url": poster[1], "license": license_link[1], "author": author[1] if author else None,
            "viewer_presets": config.get("settings", {}).get("cameras", [])}


def decode_compat(raw, output, count):
    source = PlyData.read(raw, mmap="r")
    if [el.name for el in source.elements] != ["vertex"]:
        raise ValueError("Expected Gaussian geometry without mesh faces.")
    data = source["vertex"].data
    fields = data.dtype.names
    higher = [name for name in fields if name.startswith("f_rest_")]
    if (set(ATTRIBUTES) - set(fields) or len(data) != count or len(higher) not in (0, 9, 24, 45)
            or set(higher) != {f"f_rest_{i}" for i in range(len(higher))}):
        raise ValueError("Invalid Gaussian schema, SH sequence or Gaussian count.")
    for key in (*[k for k in ATTRIBUTES if k != "opacity"], *higher):
        if data.dtype[key].kind != "f" or not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite or nonfloat Gaussian field: {key}")
    for start in range(0, len(data), 100_000):
        batch = data[start:start+100_000]
        quat = np.column_stack([batch[f"rot_{i}"] for i in range(4)]).astype(float)
        scales = np.exp(np.column_stack([batch[f"scale_{i}"] for i in range(3)]).astype(float))
        if (np.linalg.norm(quat, axis=1) <= 1e-12).any() or not ((scales > 0) & np.isfinite(scales)).all():
            raise ValueError("Invalid quaternion or scale.")
    opacity = data["opacity"]
    if np.isnan(opacity).any():
        raise ValueError("NaN opacity.")
    unstable = np.isinf(opacity)
    if not output.exists():
        if unstable.any():
            temp = output.with_suffix(".compatible.ply")
            shutil.copyfile(raw, temp)
            with temp.open("r+b") as stream:
                copy = PlyData.read(stream, mmap="r+")["vertex"].data
                copy["opacity"][unstable] = np.copysign(1000.0, opacity[unstable])
                copy.flush()
            temp.replace(output)
        else:
            output.hardlink_to(raw)
    actual = PlyData.read(output, mmap="r")["vertex"].data
    if not np.array_equal(expit(actual["opacity"].astype(float)), expit(opacity.astype(float))) or (
        unstable.any() and (not np.array_equal(actual["opacity"][~unstable], opacity[~unstable])
                            or any(not np.array_equal(actual[k], data[k]) for k in fields if k != "opacity"))
    ):
        raise ValueError("Sanitation unexpectedly altered Gaussian attributes.")
    if not np.isfinite(actual["opacity"]).all():
        raise ValueError("Output opacity remains nonfinite.")
    return {"gaussians": count, "attributes": fields, "higher_sh_fields": len(higher),
            "decoded_sha256": sha256_file(raw), "ply_sha256": sha256_file(output),
            "ply_bytes": output.stat().st_size, "positive_infinite_opacity": int(np.isposinf(opacity).sum()),
            "negative_infinite_opacity": int(np.isneginf(opacity).sum()),
            "sanitation": "signed infinity to +/-1000, exact float64 sigmoid equality" if unstable.any() else "none"}


def run(scene, root, decoder):
    version = subprocess.check_output([*decoder, "--version"], stderr=subprocess.STDOUT, text=True)
    if VERSION not in version:
        raise ValueError(f"Expected SplatTransform {VERSION}, observed {version}.")
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise OSError("Insufficient free space for raw and compatible Gaussian data.")
    directory = root / scene
    source = directory / "source"
    source.mkdir(parents=True, exist_ok=True)
    details = scene_metadata(SCENES[scene])
    root_meta = source / Path(urlsplit(details["asset_url"]).path).name
    assets = {root_meta.name: fetch(details["asset_url"], root_meta)}
    meta = load_json(root_meta)
    bundles = [root_meta.name]
    decode_meta = root_meta
    flags = []
    if root_meta.name == "lod-meta.json":
        lod = list(lod_files(meta["tree"]))
        selected = sorted({index for index, _ in lod})
        bundles = [meta["filenames"][i] for i in selected]
        count = sum(n for _, n in lod)
        decode_meta = source / "selected-lod-meta.json"
        write_json(decode_meta, lod_zero_manifest(meta, selected, count))
        flags = ["--select-lod", "0"]
    elif root_meta.name == "meta.json":
        count = meta["count"]
    else:
        raise ValueError("Unexpected SuperSplat Gaussian delivery format.")
    for relative in bundles:
        bundle = allowed_relative(relative)
        if relative not in assets:
            assets[relative] = fetch(urljoin(details["asset_url"], relative), source / bundle)
        for group in load_json(source / bundle).values():
            if isinstance(group, dict):
                for filename in group.get("files", ()):
                    item = bundle.parent / allowed_relative(filename)
                    assets[str(item)] = fetch(urljoin(details["asset_url"], str(item)), source / item)
    ref = directory / "reference_images/publisher.webp"
    poster = fetch(details["reference_url"], ref)
    with Image.open(ref) as picture:
        picture.verify()
    write_json(source / "source_manifest.json", {"assets": assets, **details})
    name = "point_cloud.decoder.ply"
    raw = source / name
    if not raw.exists():
        temporary = raw.with_name("pending.decoder.ply")
        subprocess.run([*decoder, "--gpu", "cpu", *flags, str(decode_meta), str(temporary)], check=True)
        temporary.replace(raw)
    metrics = decode_compat(raw, directory / "point_cloud.ply", count)
    report = directory / "preprocessing_report.json"
    previous = load_json(report) if report.is_file() else {}
    write_json(report, {**previous, "decode": metrics, "decoder_version": VERSION})
    write_json(directory / "manifest.json", {
        **details, "scene_id": scene, "source_scene_id": SCENES[scene], "synthetic": False,
        "reconstruction_provenance": "pretrained_public_3dgs", "camera_registration_status": "unavailable",
        "camera_preset_note": "Public viewer framing, no calibrated reconstruction or poster camera",
        "ply_format": "graphdeco-compatible", "scale_encoding": "log", "opacity_encoding": "logit",
        "quaternion_order": "wxyz", "color_encoding": "sh_dc", "gaussian_count": count,
        "original_asset_format": "SuperSplat streamed SOG LOD0" if flags else "SuperSplat unbundled SOG",
        "original_manifest_sha256": assets[root_meta.name]["sha256"], "source_inventory_sha256": object_hash(assets),
        "downloaded_bytes": sum(a["bytes"] for a in assets.values()), "poster": poster, **metrics,
    })
    print(scene, count, metrics["ply_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=tuple(SCENES), required=True)
    parser.add_argument("--root", type=Path, default=Path("data/reconstruction/incoming"))
    parser.add_argument("--decoder", nargs="+", required=True)
    options = parser.parse_args()
    run(options.scene, options.root, options.decoder)

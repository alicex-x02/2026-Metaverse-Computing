"""Fetch the public FUNES OBJ assets and inventory geometry and materials."""

import argparse
import hashlib
import json
import math
import shlex
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urljoin

import requests

ROOT = Path(__file__).resolve().parents[1]
MESHES = {
    "detroit-observatory": ("Detroit_Observatory_glb_b6f47bc796.obj", 46_381_066),
    "haines-shoe-house": ("The_Shoe_House_glb_49d86ef45c.obj", 24_948_417),
    "gyeongju-tower": ("Gyeongju_Tower_from_vertex_b03bae5c6f.obj", 11_341_522),
}
CDN = "https://cdn.funes.world/"


def fetch(session: requests.Session, url: str, path: Path, size: int | None = None) -> int:
    if path.exists():
        if not path.is_file() or (size is not None and path.stat().st_size != size):
            raise ValueError(f"Existing file has an unexpected size or type: {path}")
        return 200
    path.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=(15, 60)) as response:
        if size is None and response.status_code in (403, 404):
            return response.status_code
        response.raise_for_status()
        if "html" in response.headers.get("Content-Type", "").lower():
            raise ValueError(f"Expected an asset at {url}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(chunk)
                stream.close()
                if size is not None and temp.stat().st_size != size:
                    raise ValueError(f"Downloaded byte count does not match the catalog: {url}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return 200


def inspect_obj(path: Path) -> dict:
    counts = Counter()
    use_materials = Counter()
    face_sizes = Counter()
    references = []
    objects = []
    minimum = [math.inf] * 3
    maximum = [-math.inf] * 3
    vertex_colors = 0
    material = ""
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            kind, *values = fields
            counts[kind] += 1
            if kind == "v":
                coordinates = list(map(float, values[:3]))
                if len(coordinates) != 3 or not all(map(math.isfinite, coordinates)):
                    raise ValueError(f"Invalid vertex in {path}")
                minimum = list(map(min, minimum, coordinates))
                maximum = list(map(max, maximum, coordinates))
                vertex_colors += len(values) >= 6
            elif kind == "f":
                face_sizes[len(values)] += 1
                use_materials[material] += len(values) - 2
                counts["faces_with_uv"] += all("/" in v and v.split("/")[1] for v in values)
            elif kind == "usemtl":
                material = " ".join(values)
            elif kind == "mtllib":
                references.extend(shlex.split(line.strip().partition(" ")[2]))
            elif kind == "o":
                objects.append(" ".join(values))
    if not counts["v"] or not face_sizes or min(face_sizes) < 3:
        raise ValueError(f"No valid mesh geometry in {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": digest,
        "vertices": counts["v"], "faces": counts["f"], "triangles": use_materials.total(),
        "face_sizes": dict(face_sizes), "bounds": [minimum, maximum], "objects": objects,
        "vertex_colors": vertex_colors, "uv_coordinates": counts["vt"],
        "faces_with_uv": counts["faces_with_uv"], "normals": counts["vn"],
        "triangles_by_material": dict(use_materials), "mtllib": sorted(set(references)),
    }


def download_materials(session: requests.Session, obj_url: str, obj: Path, report: dict) -> dict:
    def fetch_relative(name: str, base: str) -> tuple[int, Path]:
        if Path(name).name != name or name in (".", "..") or "\\" in name or ":" in name:
            raise ValueError(f"Unsupported relative asset name: {name}")
        target = obj.parent / name
        return fetch(session, urljoin(base, quote(name)), target), target

    materials = {}
    for name in report["mtllib"]:
        status, path = fetch_relative(name, obj_url)
        textures = {}
        if status == 200:
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                fields = shlex.split(line, comments=True)
                if len(fields) >= 2 and fields[0].lower().startswith("map_"):
                    texture = fields[-1]
                    textures[texture], _ = fetch_relative(texture, urljoin(obj_url, quote(name)))
        materials[name] = {"http_status": status, "textures": textures}
    return materials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=MESHES, action="append", help="limit to this scene")
    parser.add_argument("--inspect-only", action="store_true", help="inventory existing OBJ files without network")
    args = parser.parse_args()
    with requests.Session() as session:
        for slug in dict.fromkeys(args.scene or MESHES):
            filename, size = MESHES[slug]
            path = ROOT / "data/meshes/funes" / slug / filename
            url = urljoin(CDN, filename)
            if not args.inspect_only:
                fetch(session, url, path, size)
            report = {"scene": slug, "source": url, **inspect_obj(path)}
            if not args.inspect_only:
                report["material_assets"] = download_materials(session, url, path, report)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

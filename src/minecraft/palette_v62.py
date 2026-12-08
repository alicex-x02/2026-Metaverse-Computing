"""Extract a version-locked vanilla texture palette and separate safe editable IDs."""

import hashlib
import io
import json
import re
import time
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from skimage.color import rgb2lab

from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json

ASSETS = "assets/minecraft/"
FACES = ("up", "down", "north", "east", "south", "west")
IDENTIFIER = re.compile(r"minecraft:[a-z0-9_]+")


def validate_client(jar, version, expected_hash):
    with jar.open("rb") as file:
        digest = hashlib.file_digest(file, "sha1").hexdigest()
    if digest != expected_hash:
        raise ValueError("Client JAR differs from the official pinned SHA-1.")
    with ZipFile(jar) as archive:
        metadata = json.loads(archive.read("version.json"))
    if metadata["id"] != version:
        raise ValueError("Client JAR version does not match the palette policy.")
    return digest


def qualified(path):
    return path.removeprefix("minecraft:")


def selector(criteria, properties):
    for key, value in criteria.items():
        if key == "OR":
            ok = any(selector(item, properties) for item in value)
        elif key == "AND":
            ok = all(selector(item, properties) for item in value)
        else:
            invert = value.startswith("!")
            ok = (properties.get(key) in value.removeprefix("!").split("|")) != invert
        if not ok:
            return False
    return True


def variants(definition, properties):
    if "variants" in definition:
        alternatives = sorted(definition["variants"].items(), key=lambda item: (-len(item[0]), item[0]))
        for keys, entry in alternatives:
            criteria = dict(item.split("=", 1) for item in keys.split(",") if item)
            if selector(criteria, properties):
                return entry if isinstance(entry, list) else [entry]
    else:
        return [part for item in definition.get("multipart", []) if selector(item.get("when", {}), properties)
                for part in (item["apply"] if isinstance(item["apply"], list) else [item["apply"]])]
    return []


def texture_key(value, textures):
    seen = set()
    while value.startswith("#"):
        if value in seen:
            raise ValueError("Cyclic texture variable")
        seen.add(value)
        value = textures[value[1:]]
    return qualified(value)


def rotated_face(face, model):
    vectors = dict(zip(FACES, ((0, 1, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0),
                              (0, 0, 1), (-1, 0, 0)), strict=True))
    x, y, z = vectors[face]
    for _ in range((model.get("x", 0)//90) % 4):
        y, z = z, -y
    for _ in range((model.get("y", 0)//90) % 4):
        x, z = -z, x
    return next(key for key, value in vectors.items() if value == (x, y, z))


def sample_stats(rgb):
    lab = rgb2lab(rgb.astype(float)/255)
    lum = lab[..., 0]
    horizontal = abs(np.diff(lum, axis=1)).mean() if lum.shape[1] > 1 else 0.0
    vertical = abs(np.diff(lum, axis=0)).mean() if lum.shape[0] > 1 else 0.0
    return {"rgb": rgb.mean(axis=(0, 1)).tolist(), "lab": lab.mean(axis=(0, 1)).tolist(),
            "luma_std": float(lum.std()), "edge_strength": float((horizontal+vertical)/2),
            "edge_bias": float((horizontal-vertical) / max(1e-6, horizontal+vertical))}


class Assets:
    def __init__(self, archive):
        self.archive = archive
        names = [item.filename for item in archive.infolist() if item.filename.startswith(ASSETS) and not item.is_dir()]
        self.names = set(names)
        if len(names) != len(self.names):
            raise ValueError("Client contains duplicate Minecraft assets.")
        self.models, self.textures = {}, {}

    def model(self, path, parents=()):
        path = qualified(path)
        if path in parents:
            raise ValueError("Cyclic model parents")
        if path in self.models:
            return self.models[path]
        raw = json.loads(self.archive.read(f"{ASSETS}models/{path}.json"))
        base = self.model(raw["parent"], (*parents, path)) if "parent" in raw else {}
        result = {"textures": {**base.get("textures", {}), **raw.get("textures", {})},
                  "elements": raw.get("elements", base.get("elements", []))}
        self.models[path] = result
        return result

    def texture(self, path):
        filename = f"{ASSETS}textures/{path}.png"
        with Image.open(io.BytesIO(self.archive.read(filename))) as image:
            rgba = image.convert("RGBA")
        animated = filename+".mcmeta" in self.names or rgba.height != rgba.width
        if rgba.height > rgba.width:
            rgba = rgba.crop((0, 0, rgba.width, rgba.width))
        return rgba, animated

    def texture_info(self, path):
        if path not in self.textures:
            rgba, animated = self.texture(path)
            pixels = np.asarray(rgba)
            opaque = pixels[..., 3] == 255
            stats = sample_stats(pixels[..., :3])
            if opaque.any() and not opaque.all():
                stats["rgb"] = pixels[..., :3][opaque].mean(axis=0).tolist()
                stats["lab"] = rgb2lab(np.asarray(stats["rgb"])/255).tolist()
            self.textures[path] = {**stats, "alpha_min": int(pixels[..., 3].min()), "animated": animated}
        return self.textures[path]

    def appearance(self, name, default):
        definition = json.loads(self.archive.read(f"{ASSETS}blockstates/{qualified(name)}.json"))
        choices = variants(definition, default)
        if not choices:
            raise ValueError("Unresolved default blockstate variant")
        selected = choices[0]
        resolved = self.model(selected["model"])
        elements, variables = resolved["elements"], resolved["textures"]
        faces = {}
        tinted = any("tintindex" in face for element in elements for face in element.get("faces", {}).values())
        for element in elements:
            for side, face in element.get("faces", {}).items():
                try:
                    path = texture_key(face["texture"], variables)
                    self.texture_info(path)
                    faces.setdefault(rotated_face(side, selected), path)
                except (KeyError, ValueError):
                    continue
        cube = (len(elements) == 1 and elements[0]["from"] == [0, 0, 0] and elements[0]["to"] == [16, 16, 16]
                and not elements[0].get("rotation") and set(faces) == set(FACES) and "multipart" not in definition)
        if not faces and "particle" in variables:
            particle = texture_key(variables["particle"], variables)
            self.texture_info(particle)
            faces["particle"] = particle
        if not faces:
            raise ValueError("No texture resolved")
        stats = {face: self.texture_info(path) for face, path in faces.items()}
        return {"models": [item["model"] for item in choices], "selected_model": selected, "faces": faces,
                "face_stats": stats, "cube": cube, "tinted": tinted, "multipart": "multipart" in definition,
                "variant_count": len(choices), "alpha_min": min(row["alpha_min"] for row in stats.values()),
                "animated": any(row["animated"] for row in stats.values())}


def classify(name, state_count, appearance, opts, behavior=None):
    raw = qualified(name)
    family = next((key for key, pattern in opts["family_patterns"].items() if re.fullmatch(pattern, raw)), "unsuitable")
    gravity = bool(re.fullmatch(r"sand|red_sand|gravel|.*_concrete_powder|suspicious_.*|dragon_egg|.*anvil", raw))
    fluid = raw in {"lava", "water", "bubble_column"}
    physical = behavior or {}
    if appearance is None:
        details = ["missing_texture"]
    else:
        details = [label for label, flag in (("non_cube", not appearance["cube"]), ("transparent", appearance["alpha_min"] < 255),
                   ("animated", appearance["animated"]), ("tinted", appearance["tinted"]),
                   ("multiple_models", appearance["variant_count"] != 1)) if flag]
    reasons = details + [label for label, flag in (("gravity", gravity), ("fluid", fluid),
              ("light_emitting", physical.get("emitLight", 0) > 0),
              ("transparent_in_game", physical.get("transparent", False)),
              ("non_block_collision", physical.get("boundingBox", "block") != "block"),
              ("state_dependent", state_count != 1), ("outside_static_architectural_families", family == "unsuitable")) if flag]
    return {"family": family, "eligible": not reasons, "reasons": reasons, "gravity": gravity, "fluid": fluid,
            "game_traits": {key: physical.get(key) for key in ("emitLight", "filterLight", "transparent", "boundingBox", "material")},
            "physics_basis": "static family, vanilla cube asset and checked state table" if not reasons else None}


def verify_registry(blocks, registries):
    keys = registries["minecraft:block"]["entries"].keys()
    if blocks.keys() != keys or any(not IDENTIFIER.fullmatch(key) for key in keys):
        raise ValueError("Official block list and registry IDs disagree or have invalid names.")
    for name, spec in blocks.items():
        properties = spec.get("properties", {})
        observed = {tuple(sorted(row.get("properties", {}).items())) for row in spec["states"]}
        expected = {tuple(zip(properties, values, strict=True)) for values in product(*properties.values())}
        expected = {tuple(sorted(row)) for row in expected}
        if observed != expected or sum(bool(row.get("default")) for row in spec["states"]) != 1:
            raise ValueError(f"Invalid official state table for {name}")


def verify_behavior(official, records):
    by_id = {f"minecraft:{row['name']}": row for row in records}
    if by_id.keys() != official.keys() or len(by_id) != len(records):
        raise ValueError("Supplementary behavior IDs differ from the official block report.")
    for key, item in official.items():
        states = item["states"]
        default = next(state["id"] for state in states if state.get("default"))
        row = by_id[key]
        if (default, states[0]["id"], states[-1]["id"]) != (row["defaultState"], row["minStateId"], row["maxStateId"]):
            raise ValueError("Supplementary behavior block states do not match the official release.")
    return by_id


def build(client, source, destination, opts):
    started = time.perf_counter()
    sha = validate_client(client, opts["version"], opts["client_sha1"])
    blocks = source/"blocks.json"
    registries = source/"registries.json"
    behavior_path = source.parent.parent/"prismarine-1.19-blocks.json"
    behavior_hash = sha256_file(behavior_path)
    if behavior_hash != opts["behavior_sha256"]:
        raise ValueError("Supplementary behavior dataset differs from its pinned release.")
    identity = {"version": opts["version"], "client_sha1": sha, "server_sha1": opts["server_sha1"],
                "blocks_sha256": sha256_file(blocks), "registries_sha256": sha256_file(registries),
                "behavior_sha256": behavior_hash, "policy": object_hash(opts), "implementation": sha256_file(Path(__file__))}
    files = ("source_palette_manifest.json", "minecraft_block_registry.json", "resolved_palette_metadata.json",
             "eligible_material_registry.json", "excluded_material_report.json", "texture_descriptor_report.json",
             "architectural_suitability_report.json")
    manifest = destination/files[0]
    if manifest.is_file():
        saved = load_json(manifest)
        if (saved["identity"] == identity and all((destination/name).is_file() and sha256_file(destination/name) == digest
                for name, digest in saved["artifact_hashes"].items())):
            return load_json(destination/files[2]), {**saved, "cache_hit": True, "load_seconds": time.perf_counter()-started}
    destination.mkdir(parents=True, exist_ok=True)
    official = load_json(blocks)
    verify_registry(official, load_json(registries))
    behavior = verify_behavior(official, load_json(behavior_path))
    meta, excluded, eligible = {}, {}, {}
    extraction = time.perf_counter()
    with ZipFile(client) as archive:
        assets = Assets(archive)
        for name, record in official.items():
            default = next(state.get("properties", {}) for state in record["states"] if state.get("default"))
            try:
                info = assets.appearance(name, default)
                failure = None
            except (KeyError, ValueError) as exc:
                info, failure = None, str(exc)
            validated = classify(name, len(record["states"]), info, opts, behavior[name])
            if not validated["eligible"]:
                excluded[name] = {**validated, "resolution_failure": failure}
            if info is not None:
                meta[name] = {**info, **validated, "default": default}
            if validated["eligible"]:
                eligible[name] = meta[name]
    for name, doc in zip(files[1:], (official, meta, eligible, excluded,
            {key: item["face_stats"] for key, item in meta.items()},
            {key: {"family": item["family"], "eligible": item["eligible"], "reasons": item["reasons"]}
             for key, item in (meta | excluded).items()}), strict=True):
        write_json(destination/name, doc)
    saved = {"identity": identity, "client_jar": str(client), "metadata_source": str(source), "behavior_source": str(behavior_path),
             "registered": len(official), "resolved": len(meta), "eligible": len(eligible), "excluded": len(excluded),
             "texture_extraction_seconds": time.perf_counter()-extraction, "build_seconds": time.perf_counter()-started,
             "artifact_hashes": {name: sha256_file(destination/name) for name in files[1:]}}
    write_json(manifest, saved)
    return meta, {**saved, "cache_hit": False, "load_seconds": 0}

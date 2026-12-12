"""Plan, resume, and verify unchanged experiment artifacts in a GDMC world."""

import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
from gdpc.exceptions import InterfaceConnectionError, InterfaceInternalError
from requests import RequestException

from src.experiments.artifacts import load_json, sha256_file, write_json
from src.minecraft.block_data import AIR, BlockData, read_schematic
from src.minecraft.live import block_state, state_matches

TILE = 24
READ_ERRORS = (InterfaceConnectionError, InterfaceInternalError, RequestException, OSError)


def artifact(path):
    if path.suffix == ".npz":
        data = BlockData.load_npz(path)
    elif path.suffix == ".schem":
        data = read_schematic(path)
    else:
        raise ValueError("Expected a BlockData .npz or .schem file.")
    coords, indices, dims = data.coordinates, data.palette_indices, data.dimensions
    if (coords.ndim != 2 or coords.shape[1:] != (3,) or not np.issubdtype(coords.dtype, np.integer)
            or indices.shape != (len(coords),) or not np.issubdtype(indices.dtype, np.integer)
            or not len(coords) or min(dims) <= 0 or np.any(coords < 0) or np.any(coords >= dims)
            or np.any(indices < 0) or np.any(indices >= len(data.palette))):
        raise ValueError(f"Malformed BlockData: {path}")
    blocks = {tuple(map(int, point)): data.palette[int(index)]
              for point, index in zip(coords, indices, strict=True)}
    if len(blocks) != len(coords):
        raise ValueError(f"Repeated coordinates: {path}")
    for state in set(blocks.values()):
        if block_state(state)[0] in AIR:
            raise ValueError(f"Sparse building artifact contains air: {path}")
    minimum = coords.min(axis=0)
    size = tuple(map(int, coords.max(axis=0) - minimum + 1))
    normalized = {tuple(p - int(low) for p, low in zip(point, minimum, strict=True)): state
                  for point, state in blocks.items()}
    return normalized, size


def local_runs(config):
    output = {}
    basesh = None
    for name, (report, key) in config["conditions"].items():
        index = Path("outputs/reports") / report / "run_index.json"
        if not index.is_file() or not (folder := load_json(index).get(key)):
            raise ValueError(f"Missing local historical result {name}: {index}")
        run = Path(folder)
        meta = load_json(run / "run_config.json")
        metrics = load_json(run / "metrics.json")
        if (meta["scene_id"] != config["scene"] or meta["resolution"] != config["resolution"]
                or load_json(run / "status.json")["status"] != "completed"):
            raise ValueError(f"Wrong scene, scale or status for {run}.")
        path = run / "block_data.npz"
        digest = sha256_file(path)
        if digest != metrics["final_block_data_sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {path}")
        initial = metrics["initial_block_data_sha256"]
        if basesh is None:
            basesh = initial
        expected_initial = config.get("expected_initial_digests", {}).get(name, basesh)
        if initial != expected_initial:
            raise ValueError(f"Incompatible initial BlockData for {run}.")
        version = (meta.get("agent_version") or "v1") if meta["method"] != "baseline" else None
        item = {"condition": name, "source": str(path), "source_sha256": digest,
                "schematic": str(run / "building.schem"), "run_id": meta["run_id"],
                "initial_sha256": initial, "method": meta["method"], "agent_version": version,
                "model": meta.get("actual_model_id"), "sam": meta["method"] == "llm_sam"}
        output[name] = item
    return output


def layout(config, *, selection=None, source=None, start=None, verified_catalog=None):
    if source:
        catalog = {"custom": {"condition": "custom", "source": str(source), "source_sha256": sha256_file(source),
                              "method": "custom", "model": None, "sam": False, "agent_version": None}}
        rows = [["custom"]]
    else:
        catalog = local_runs(config) if verified_catalog is None else verified_catalog
        rows = [[selection]] if selection and selection not in {name for row in config["rows"] for name in row} else config["rows"]
        if start and selection:
            rows = [[selection]]
    x0, z0 = start if start else config["origin"]
    x, z = x0, z0
    slots, seen = [], {}
    for i, row in enumerate(rows, 1):
        depth = 0
        for j, name in enumerate(row, 1):
            source_item = catalog[name]
            blocks, size = artifact(Path(source_item["source"]))
            width, _, length = size
            slot = f"r{i}c{j}"
            digest = source_item["source_sha256"]
            slots.append({**source_item, "slot": slot, "xz": [x, z], "size": list(size), "source_blocks": len(blocks),
                          "sign_xz": [x + width // 2, z - 4], "identical_to": seen.get(digest)})
            seen.setdefault(digest, slot)
            depth = max(depth, length)
            x += width + config["spacing"]
        x = x0
        z += depth + config["aisle"]
    if sum(s["source_blocks"] for s in slots) > config["max_blocks"]:
        raise ValueError("Planned deployment exceeds the total block limit.")
    if any(max(abs(slot["xz"][0]), abs(slot["xz"][1])) + max(slot["size"]) >= 29_999_984 for slot in slots):
        raise ValueError("Planned deployment exceeds Minecraft coordinate limits.")
    xmax = max(s["xz"][0] + s["size"][0] - 1 for s in slots)
    zmax = max(s["xz"][1] + s["size"][2] - 1 for s in slots)
    return {"scene": config["scene"] if not source else "custom", "resolution": config["resolution"] if not source else None,
            "anchor": [x0 - 5, z0 - 4], "bounds_xz": [[x0 - 5, z0 - 4], [xmax, zmax]],
            "slots": slots, "available_unselected": sorted(set(catalog) - {s["condition"] for s in slots})}


def tiles(origin, size):
    for offset in product(*(range(0, span, TILE) for span in size)):
        start = tuple(a + b for a, b in zip(origin, offset, strict=True))
        span = tuple(min(TILE, extent - index) for extent, index in zip(size, offset, strict=True))
        token = ",".join(map(str, offset))
        yield token, start, span


def expected_tiles(slot):
    blocks, size = artifact(Path(slot["source"]))
    if list(size) != slot["size"] or sha256_file(Path(slot["source"])) != slot["source_sha256"]:
        raise ValueError("Artifact changed since planning.")
    origin = slot["origin"]
    groups = defaultdict(dict)
    for point, state in blocks.items():
        token = ",".join(str(n // TILE * TILE) for n in point)
        groups[token][tuple(a + b for a, b in zip(origin, point, strict=True))] = state
    for token, start, span in tiles(origin, size):
        yield token, start, span, groups.get(token, {})


def difference(expected, observed):
    missing = expected.keys() - observed.keys()
    extra = observed.keys() - expected.keys()
    shared = expected.keys() & observed.keys()
    wrong_id = {pos for pos in shared if block_state(expected[pos])[0] != observed[pos][0]}
    wrong_state = {pos for pos in shared - wrong_id if not state_matches(expected[pos], observed[pos])}
    return missing, extra, wrong_id, wrong_state


def observation(plan, ground):
    (x0, z0), (x1, _) = plan["bounds_xz"]
    return [(x0 + x1) // 2, min(ground + max(105, (x1 - x0) // 2), 300), z0 - max(45, (x1 - x0) // 2), 0, 38]


def prepare_world(world, plan):
    (x0, z0), (x1, z1) = plan["bounds_xz"]
    shades = world.height(x0, z0, x1 - x0 + 1, z1 - z0 + 1)
    if shades.size != (x1 - x0 + 1) * (z1 - z0 + 1) or (low := int(shades.min())) != int(shades.max()):
        raise ValueError("The exhibition, signs and aisle need an empty, level footprint. Choose another origin.")
    if low < -64 or max(low + slot["size"][1] for slot in plan["slots"]) > 320:
        raise ValueError("Building extends beyond the Overworld build height.")
    above = max(slot["size"][1] for slot in plan["slots"])
    plan.update({"ground_y": low, "version": world.version, "world_marker": "R2C " + uuid4().hex[:9],
                 "origin_view": observation(plan, low), "bbox": [[x0, low, z0], [x1, low + above - 1, z1]]})
    for slot in plan["slots"]:
        x, z = slot["xz"]
        w, h, d = slot["size"]
        sx, sz = slot["sign_xz"]
        slot.update(origin=[x, low, z], sign=[sx, low, sz], bbox=[[x, low, z], [x+w-1, low+h-1, z+d-1]],
                    view=[x+w//2, low+h+20, z-38, 0, 34], started_tiles=[], status="planned")
        for _, start, span in tiles(slot["origin"], slot["size"]):
            if world.snapshot(start, span):
                raise ValueError(f"{slot['slot']} intersects existing blocks at {start}.")
    for px, pz in (plan["anchor"], *(slot["sign_xz"] for slot in plan["slots"])):
        state, _ = world.read((px, low, pz))
        if state[0] not in AIR:
            raise ValueError(f"Sign location is occupied at {(px, low, pz)}.")
    return plan


def open_exhibition(world, plan, manifest):
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.is_file():
        saved = load_json(manifest)
        from_plan = [(s["slot"], s["xz"], s["source_sha256"]) for s in plan["slots"]]
        from_saved = [(s["slot"], s["xz"], s["source_sha256"]) for s in saved["slots"]]
        if from_plan != from_saved or world.version != saved["version"]:
            raise ValueError("Deployment manifest, source or Minecraft version differs from the saved run.")
        plan = saved
    else:
        prepare_world(world, plan)
        write_json(manifest, plan)
    px, pz = plan["anchor"]
    anchor = px, plan["ground_y"], pz
    display = plan.get("display_name", "Seem Kirke" if plan["scene"] != "custom" else "Custom Build")
    marker_lines = [plan["world_marker"], "Reality2Craft", display, "Exhibition"]
    marker = world.sign_text(anchor)
    if marker != marker_lines:
        if (any(s["started_tiles"] for s in plan["slots"]) or marker not in (None, [""] * 4)):
            raise ValueError(f"Expected exhibition marker differs at {anchor}. Check the open world.")
        world.write_sign(anchor, marker_lines)
    return plan


def fill_tile(world, start, span, expected, batch_size, progress):
    for attempt in range(1, 4):
        current = world.snapshot(start, span)
        missing, extra, wrong_id, wrong_state = difference(expected, current)
        if extra or wrong_id or wrong_state:
            cells = sorted(extra | wrong_id | wrong_state)[:4]
            raise ValueError(f"Collision or changed state at {cells}. No blocks overwritten.")
        if not missing:
            return
        pending = [(pos, expected[pos]) for pos in sorted(missing)]
        try:
            for index in range(0, len(pending), batch_size):
                batch = pending[index:index + batch_size]
                progress["http_write_batches"] += 1
                progress["transmitted_blocks"] += len(batch)
                answers = world.write(batch)
                if len(answers) != len(batch) or not all(ok for ok, _ in answers):
                    progress["write_errors"].append(str([answer for answer in answers if not answer[0]][:5]))
                    break
        except READ_ERRORS as error:
            progress["write_errors"].append(str(error))
        if attempt < 3:
            time.sleep(.25 * attempt)
    remaining = difference(expected, world.snapshot(start, span))
    if any(remaining):
        raise RuntimeError(f"Tile at {start} remains incomplete after three attempts.")


def verify(world, slot):
    count = [0, 0, 0, 0]
    examples = [[], [], [], []]
    for _, start, span, expected in expected_tiles(slot):
        for index, cells in enumerate(difference(expected, world.snapshot(start, span))):
            count[index] += len(cells)
            examples[index].extend(sorted(cells)[:max(0, 8 - len(examples[index]))])
    missing, extra, wrong_id, wrong_state = count
    total = slot["source_blocks"]
    actual = total - missing - wrong_id - wrong_state
    return {"verification": "all cells in each bounding box, GDMC structure NBT", "placed_blocks": actual,
            "attempted_blocks": min(total, slot.get("transfer", {}).get("attempted_blocks",
                                     slot.get("transfer", {}).get("transmitted_blocks", 0))),
            "failed_blocks": total - actual, "missing_blocks": missing, "extra_blocks": extra,
            "material_mismatch": wrong_id, "state_mismatch": wrong_state, "mismatch_xyz_examples": examples,
            "occupancy_match_rate": (total - missing) / (total + extra), "block_state_match_rate": actual / total,
            "state_policy": "compare explicit source properties; allow vanilla defaults for unspecified properties",
            "verified": not any(count)}


def deploy(world, plan, slot, manifest, batch_size):
    if not 1 <= batch_size <= 2048:
        raise ValueError("Batch size must be between 1 and 2,048.")
    started = time.monotonic()
    data, _ = artifact(Path(slot["source"]))
    world.validate_palette(data.values(), slot["origin"])
    stats = slot.setdefault("transfer", {"http_write_batches": 0, "transmitted_blocks": 0, "write_errors": []})
    blocks_by_tile = list(expected_tiles(slot))
    stats.setdefault("attempted_blocks", sum(len(expected) for token, _, _, expected in blocks_by_tile
                                             if token in slot["started_tiles"]))
    needs_transfer = False
    for token, origin, size, expected in blocks_by_tile:
        found = world.snapshot(origin, size)
        missing, extra, wrong_id, wrong_state = difference(expected, found)
        if extra or wrong_id or wrong_state or (found and token not in slot["started_tiles"]):
            raise ValueError(f"{slot['slot']} has unexpected blocks at {origin}.")
        needs_transfer |= bool(missing)
    slot.update(status="in_progress")
    write_json(manifest, plan)
    try:
        if needs_transfer:
            total = 0
            for token, origin, size, expected in blocks_by_tile:
                if not expected:
                    continue
                if token not in slot["started_tiles"]:
                    slot["started_tiles"].append(token)
                    stats["attempted_blocks"] += len(expected)
                    write_json(manifest, plan)
                fill_tile(world, origin, size, expected, batch_size, stats)
                total += len(expected)
                write_json(manifest, plan)
                print(f"{slot['slot']} {slot['condition']}: {total:,}/{slot['source_blocks']:,}", flush=True)
        report = verify(world, slot)
        slot["validation"] = report
        if not report["verified"]:
            raise RuntimeError(f"{slot['slot']} did not pass full world readback.")
        label = f"Agent {slot['agent_version'].upper()}" if slot["agent_version"] else slot["method"].title()
        lines = slot.get("label_lines") or [label, slot["model"] or "No model", "SAM: Yes" if slot["sam"] else "SAM: No",
                                             f"Blocks: {slot['source_blocks']}"]
        sign = tuple(slot["sign"])
        if world.sign_text(sign) not in (None, [""] * 4, lines):
            raise ValueError(f"Unexpected existing label at {sign}.")
        world.write_sign(sign, lines)
        slot["sign_text"] = lines
        slot["status"] = "verified"
        slot.pop("error", None)
        return report
    except Exception as error:
        slot.update(status="interrupted", error=str(error))
        raise
    finally:
        slot["deployment_seconds"] = round(slot.get("deployment_seconds", 0) + time.monotonic() - started, 3)
        write_json(manifest, plan)

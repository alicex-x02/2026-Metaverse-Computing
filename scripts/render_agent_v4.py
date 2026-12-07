"""Render actual V4 evidence and isomorphic archived comparison views."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.render_agent_v2 import paint_section
from src.agents.grounding.semantic_v4 import RegisteredView
from src.experiments.artifacts import load_json, write_json
from src.geometry.editing_preview import VIEWS, montage, render_view
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.interior import virtual_interior_mask


def text_card(path, title, rows):
    font = ImageFont.load_default(size=17)
    picture = Image.new("RGB", (740, max(200, 80 + 24 * len(rows))), "#f0f3f8")
    draw = ImageDraw.Draw(picture)
    draw.text((24, 22), title, font=ImageFont.load_default(size=22), fill="#152438")
    for i, row in enumerate(rows):
        draw.text((24, 68 + i * 24), str(row)[:95], font=font, fill="#152438")
    picture.save(path)
    return path


def multi_mask(run, keys, labels):
    with np.load(run / "semantic_masks.npz", allow_pickle=False) as data:
        return {labels.get(k, k): data[k] for k in keys if k in data and len(data[k])}


def coordinates(points):
    return np.asarray(sorted(points), dtype=int).reshape(-1, 3)


def audit_run(initial, run):
    before = initial.to_mock_world().blocks
    after = BlockData.load_npz(run / "block_data.npz").to_mock_world().blocks
    actual = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    approved = load_json(run / "actual_edit_diff.json")
    approved_xyz = {tuple(row["xyz"]) for row in approved}
    assert actual == approved_xyz and len(approved) == len(approved_xyz)
    assert all(before.get(tuple(row["xyz"])) == row["before"] and after.get(tuple(row["xyz"])) == row["after"]
               for row in approved)
    registry = load_json(run / "semantic_3d_registry.json")
    with np.load(run / "semantic_masks.npz", allow_pickle=False) as masks:
        protected = set(map(tuple, masks["protected"].tolist()))
        material = set()
        for action in load_json(run / "executed_actions.json"):
            if action["operation"] != "material_replacement" or not action.get("delta"):
                continue
            allowed = set(map(tuple, masks[action["instance_id"]].tolist()))
            changed = {tuple(row["xyz"]) for row in action["delta"]}
            assert changed <= allowed and not changed & protected
            material |= changed
        coverage = {}
        for suffix in ("direct", "sam_only", "agreement", "potential_sam_only", "corroborated", "inferred"):
            observed = set().union(*(set(map(tuple, masks[f"{key}_{suffix}"].tolist())) for key in registry))
            coverage[suffix] = len(observed)
    return {"actual_diff": len(actual), "material_only": len(material), "outside_approved": 0,
            "protected_material_writes": 0, "unique_grounding_voxels": coverage,
            "localized_instances": sum(bool(entry["views"]) for entry in registry.values()),
            "verified_openings": sum(bool((entry.get("opening") or {}).get("verified")) for entry in registry.values())}


def evaluate(scope, geometrical, sam, output):
    compare = load_json(Path("outputs/reports/agent-v3/run_index.json"))
    runs = {"Baseline": Path(compare["Baseline"]), "V3 geometry": Path(compare["Luna V3"]),
            "V3 + MobileSAM": Path(compare["Luna V3 + SAM"]), "V4 boxes": geometrical, "V4 + MobileSAM": sam}
    initial = BlockData.load_npz(runs["Baseline"] / "block_data.npz")
    colors = load_json(runs["Baseline"] / "run_config.json")["initial_identity"]["palette"]["rgb"]
    reference = Path("data/reconstruction/incoming/demo-building/reference_images/seem_reference.webp")
    shared_doc = load_json(sam / "shared_evidence.json")
    shared = Path(shared_doc["folder"])
    if load_json(geometrical / "shared_evidence.json") != shared_doc:
        raise ValueError("The two V4 conditions lack shared perception and localization identity.")
    tiles = output / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    pictures = []
    for view in VIEWS:
        pictures.append(("Publisher reference, pose unknown", reference))
        for label, run in runs.items():
            data = BlockData.load_npz(run / "block_data.npz")
            assert read_schematic(run / "building.schem").to_mock_world().blocks == data.to_mock_world().blocks
            path = tiles / f"{label}_{view}.png"
            render_view(data, view, path, colors)
            pictures.append((f"{label} | {view}", path))
    montage(pictures, output / "agent_v4_comparison.png", 6, 385, 290)
    report = load_json(sam / "semantic_perception.json")
    statuses = [f"{item['category']} | {item['presence']} | {'; '.join(x['name'] for x in item['instances'])}"
                for item in report["components"]]
    semantic = text_card(tiles / "semantic.png", report["building_type"], statuses)
    montage([("Publisher reference", reference), ("Actual model observation", semantic)],
            output / "semantic_perception_v4.png", 2, 620, 530)
    prompts = load_json(sam / "sam_prompt_manifest.json")
    rows = load_json(sam / "sam_mask_manifest.json")["decisions"]
    registry = load_json(sam / "semantic_3d_registry.json")
    loc_panels, sam_panels = [], []
    for view in VIEWS:
        path = shared / "registered/renders" / f"{view}.png"
        picture = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(picture)
        for prompt in prompts.values():
            loc, coordinates2d = prompt["localization"], prompt["prompt"]
            if loc["view"] != view:
                continue
            key = loc["instance_id"]
            component = registry[key]["semantic_type"]
            color = "#e15c34" if component in {"window", "door"} else "#13a186"
            draw.rectangle(coordinates2d["box"], outline=color, width=2)
            x, y = coordinates2d["box"][:2]
            draw.text((x, max(20, y-14)), f"{key} {component}", fill=color, stroke_width=1, stroke_fill="white")
            for px, py, sign in coordinates2d["points"]:
                draw.ellipse((px-4, py-4, px+4, py+4), fill="#29bb6c" if sign else "#c92e53")
        dest = tiles / f"loc_{view}.png"
        picture.save(dest)
        loc_panels.append((view, dest))
    montage(loc_panels, output / "llm_localization_v4.png", 2, 555, 440)
    for key, row in rows.items():
        label = f"{key} {registry[row['instance_id']]['semantic_type']} {row['view']}"
        overlay = shared / "registered" / row["raw_overlay"]
        finding = sam / row["accepted_mask"] if row["accepted"] else text_card(
            tiles / f"{key}_rejection.png", "Rejected", [row["rejection"]])
        sam_panels.extend([(f"{label} | prompt view", tiles / f"loc_{row['view']}.png"),
                           (f"{label} | raw", overlay), (f"{label} | verified mask", finding)])
    if sam_panels:
        montage(sam_panels, output / "sam_semantic_masks_v4.png", 3, 370, 285)
    masks = multi_mask(sam, registry, {key: f"{key[:4]} {row['semantic_type']}" for key, row in registry.items()})
    grounding = []
    for view in ("front", "back", "isometric"):
        path = tiles / f"ground_{view}.png"
        render_view(initial, view, path, colors, masks=masks)
        grounding.append((f"Editable occupied voxels | {view}", path))
    montage(grounding, output / "semantic_3d_grounding_v4.png", 3, 530, 410)
    contribution = []
    for field in ("geometry_only", "agreement", "potential_sam_only", "sam_only"):
        regions = multi_mask(sam, [f"{key}_{field}" for key in registry], {})
        mask = set().union(*(set(map(tuple, values.tolist())) for values in regions.values()))
        path = tiles / f"{field}.png"
        render_view(initial, "isometric", path, colors, masks={field: coordinates(mask)})
        contribution.append((f"{field} | {len(mask):,} unique voxels", path))
    independent = multi_mask(sam, [f"{key}_sam_only" for key in registry], {})
    selected = set().union(*(set(map(tuple, values.tolist())) for values in independent.values()))
    changed = {tuple(row["xyz"]) for row in load_json(sam / "actual_edit_diff.json")} & selected
    actual = sum(i["actual_sam_only_edits"] for i in registry.values())
    actual_path = tiles / "sam_edits.png"
    if actual:
        render_view(BlockData.load_npz(sam / "block_data.npz"), "isometric", actual_path, colors,
                    diff=dict.fromkeys(changed, (223, 68, 41)))
    else:
        text_card(actual_path, "Committed SAM-only edits", ["No independent SAM edit committed"])
    contribution.append((f"Committed SAM-only edits | {actual}", actual_path))
    montage(contribution, output / "sam_independent_contribution_v4.png", 3, 480, 350)
    for side, run in (("boxes", geometrical), ("MobileSAM", sam)):
        entries = load_json(run / "semantic_3d_registry.json")
        panels = [("Publisher evidence", reference)]
        opened = [(key, item) for key, item in entries.items() if item["semantic_type"] in {"window", "door"}]
        panels.append((f"{side} | checked openings", text_card(tiles / f"open_{side}.png", "Windows and doors",
                      [f"{key} | {item['semantic_type']} | {(item.get('opening') or {}).get('reason') or item['reason']}"
                       for key, item in opened] or ["No observed opening hypotheses"])))
        panels += [("Before | registered", tiles / "Baseline_front.png"),
                   ("After | registered", tiles / f"{'V4 boxes' if side == 'boxes' else 'V4 + MobileSAM'}_front.png")]
        for key, item in opened:
            opening = item.get("opening") or {}
            if not opening.get("cells"):
                continue
            name = opening["view"]
            image = Image.open(shared / "registered/renders" / f"{name}.png").convert("RGB")
            draw = ImageDraw.Draw(image)
            view = RegisteredView.load(shared / "registered", name)
            for collection, color in (("cells", "#da2442"), ("frame", "#07997d")):
                if opening.get(collection):
                    for x, y in view.project(opening[collection]):
                        draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
            observed = [row["prompt"]["box"] for row in prompts.values() if
                        row["localization"]["instance_id"] == key and row["localization"]["view"] == name]
            if observed:
                left, top, right, bottom = observed[0]
                bounds = (max(left-30, 0), max(top-30, 0), min(right+30, image.width), min(bottom+30, image.height))
                image = image.crop(bounds)
                image = image.resize((image.width * 3, image.height * 3), Image.Resampling.NEAREST)
            location = tiles / f"{side}_{key}_air.png"
            image.save(location)
            panels.append((f"{key} | air hypotheses and traced frame", location))
        if side == "boxes":
            functional = panels
        else:
            functional += panels
    montage(functional, output / "functional_editing_v4.png", 4, 440, 320)
    envelope = virtual_interior_mask(initial)
    panels = []
    for label, mask in (("Original occupancy", np.logical_or(envelope.protected, envelope.removal)),
                        ("Analysis envelope", envelope.envelope), ("Protected exterior", envelope.protected),
                        ("Verified core", envelope.core), ("Floor candidates", envelope.floor_candidates)):
        path = tiles / f"interior_{len(panels)}.png"
        paint_section(mask, label, path)
        panels.append((label, path))
    info = load_json(sam / "interior_report.json")
    panels.append(("Actual interior result", text_card(tiles / "interior_result.png", "Interior intervention",
                   [f"Removed blocks: {info['removed_internal_blocks']}", info["decision"]])))
    montage(panels, output / "interior_v4.png", 3, 490, 380)
    write_json(output / "run_index.json", {"campaign": scope, "runs": {name: str(run) for name, run in runs.items()},
               "results": {name: load_json(run / "metrics.json") for name, run in runs.items()},
               "ontology": dict(Counter(i["presence"] for i in report["components"])),
               "mask_acceptance": {"accepted": sum(v["accepted"] for v in rows.values()), "total": len(rows)},
               "sam_only_edits": actual})
    write_json(output / "evaluation_summary.json", {"boxes": audit_run(initial, geometrical),
                                                    "sam": audit_run(initial, sam)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geom", type=Path, required=True)
    parser.add_argument("--sam", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/reports/agent-v4"))
    args = parser.parse_args()
    evaluate("Seem Kirke 64", args.geom, args.sam, args.output)

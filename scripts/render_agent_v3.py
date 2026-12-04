"""Rebuild M-12 comparison sheets from immutable run exports."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.render_agent_v2 import paint_edit_coordinates
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.mock_world import MockWorld

VIEWS = ("isometric", "front", "back", "left")
ROLES = ("main_wall", "main_roof", "raised_wall", "raised_roof")


def table(path, title, headings, rows, *, width=1120, step=32):
    image = Image.new("RGB", (width, 92 + len(rows)*step), "#f0f3f8")
    draw = ImageDraw.Draw(image)
    draw.text((20, 14), title, font=ImageFont.load_default(size=25), fill="#182a44")
    for j, heading in enumerate(headings):
        draw.text((22+j*width//len(headings), 56), heading, font=ImageFont.load_default(size=15), fill="#1d5478")
    for i, row in enumerate(rows):
        y = 83 + i*step
        if i % 2:
            draw.rectangle((0, y-4, width, y+step-5), fill="#e3ebf3")
        for j, item in enumerate(row):
            draw.text((22+j*width//len(headings), y), str(item), font=ImageFont.load_default(size=14), fill="#182a44")
    image.save(path)


def material_crop(base, state, coords, rgb, path):
    points = np.asarray(sorted(coords))
    low = np.maximum(points.min(0)-2, 0)
    high = np.minimum(points.max(0)+3, base.dimensions)
    world = MockWorld()
    world.blocks = {p: block for p, block in state.items() if all(a <= v < b for a, v, b in zip(low, p, high, strict=True))}
    cropped = BlockData.from_mock_world(world, tuple(map(int, high-low)), tuple(map(int, low)))
    render_view(cropped, "isometric", path, rgb)


def render(output, given, reference):
    prior = load_json(Path("outputs/reports/agent-v2/run_index.json"))
    runs = {"Baseline": Path(prior["Baseline"]), "Terra V2": Path(prior["Terra"]), **given}
    for loc, digest in load_json(output / "prior_artifact_hashes.json").items():
        if sha256_file(Path(loc)) != digest:
            raise ValueError("A historical experiment artifact changed.")
    tiles = output / "tiles"
    tiles.mkdir(exist_ok=False)
    states = {name: BlockData.load_npz(p / "block_data.npz") for name, p in runs.items()}
    base = states["Baseline"]
    initial = base.to_mock_world().blocks
    colors = load_json(runs["Baseline"] / "run_config.json")["initial_identity"]["palette"]["rgb"]
    previews = {}
    for name, data in states.items():
        for view in VIEWS:
            p = tiles / f"{len(previews)}_{view}.png"
            render_view(data, view, p, colors)
            previews[name, view] = p
    montage([tile for view in VIEWS for tile in [("Publisher render, pose unavailable", reference),
                                                  *[(f"{n} | {view}", previews[n, view]) for n in runs]]],
            output / "agent_v3_comparison.png", len(runs)+1, 315, 245)
    checks = {}
    evaluation = {}
    shared_identity = None
    edit_tiles = []
    completion_tiles = []
    for name, p in given.items():
        metrics = load_json(p / "metrics.json")
        config = load_json(p / "run_config.json")
        identity = {key: config[key] for key in ("git_commit", "agent_code_sha256", "prompt_hashes", "policy_sha256",
                                                  "component_policy_sha256", "tool_registry_sha256", "reference_images")}
        if shared_identity is None:
            shared_identity = identity
        elif identity != shared_identity:
            raise ValueError("Global comparison conditions must share frozen implementation and reference identity.")
        data = states[name]
        state = data.to_mock_world().blocks
        assert state.keys() == initial.keys()
        assert state == read_schematic(p / "building.schem").to_mock_world().blocks
        assert metrics["initial_block_data_sha256"] == prior["initial_block_data_sha256"]
        difference = {pos for pos, value in state.items() if value != initial[pos]}
        assert len(difference) == metrics["material_changes"]
        records = load_json(p / "component_region_provenance.json")
        assert difference == {tuple(row["xyz"]) for row in records}
        basis = Counter(row["basis"] for row in records)
        checks[name] = {"block_data_rounded_trip": True, "occupancy_equal": True, "changed": len(difference),
                        "provenance": dict(basis), "run": str(p), "schematic": str(p / "building.schem")}
        changed = {pos: [220, 75, 47] for pos in difference}
        for view in ("isometric", "back"):
            pic = tiles / f"diff_{len(edit_tiles)}.png"
            render_view(data, view, pic, colors, diff=changed or {(-1, -1, -1): []})
            edit_tiles.append((f"{name} | {view} | {len(difference)} actual edits", pic))
        pic = tiles / f"coords_{len(edit_tiles)}.png"
        paint_edit_coordinates(changed, {}, pic)
        edit_tiles.append((f"{name} | actual coordinate footprint", pic))
        report = load_json(p / "component_completion.json")
        with np.load(p / "component_masks.npz", allow_pickle=False) as archive:
            union = set().union(*(set(map(tuple, archive[key])) for key in ROLES))
        validation = load_json(p / "global_validation_report.json")
        assert validation["valid"] and not difference & (initial.keys() - union)
        sam = load_json(p / "sam_region_utilization.json")
        transactions = load_json(p / "component_edit_transactions.json")
        evaluation[name] = {"component_states": dict(Counter(row["status"] for row in report)),
                            "components_assessed": sum(row["assessed"] for row in report),
                            "components_with_edits": sum(bool(row["edited_voxels"]) for row in report),
                            "validated_mask_union_voxels": len(union), "unclassified_or_protected_voxels": len(initial)-len(union),
                            "total_material_transactions": sum(t["state"] in {"applied", "rolled_back"} for t in transactions),
                            "rollback_count": sum(t["state"] == "rolled_back" for t in transactions),
                            "conflicting_voxels": len(load_json(p / "component_conflicts.json")["inter_component"]),
                            "sam_available": len(sam), "sam_accessible": sum(r["available"] for r in sam.values()),
                            "sam_inspected": sum(r["inspected"] for r in sam.values()),
                            "sam_incorporated": sum(r["incorporated"] for r in sam.values()),
                            "edited_by_basis": dict(basis), "mismatch_metric": "policy-based proxy",
                            "policy_mismatches_before": sum(row["mismatch_before"] or 0 for row in report),
                            "policy_mismatches_after": sum(row["mismatch_after"] or 0 for row in report),
                            "validation": validation}
        pic = tiles / f"completion_{len(completion_tiles)}.png"
        table(pic, name, ("Component", "State", "Validated", "Edited", "Scope"),
              [(r["name"][:30], r["status"], r["validated_voxels"], r["edited_voxels"], r["scope"] or "unresolved") for r in report])
        completion_tiles.append((name, pic))
    montage(edit_tiles, output / "global_edit_diff.png", 3, 425, 310)
    montage(completion_tiles, output / "component_completion_summary.png", 1, 1000, 400)
    selection = next(iter(given))
    p = given[selection]
    locations = [("Baseline", previews["Baseline", "isometric"]), ("Local geometry fragments", p/"local_geometry_regions.png"),
                 ("Exact wall, roof and tower masks", p/"component_assembly.png"),
                 ("Exact masks from the opposite view", p/"component_assembly_back.png"),
                 ("Excluded conflict and opening bands", p/"component_conflicts.png")]
    montage(locations, output / "component_assembly.png", 3, 450, 335)
    with np.load(p / "component_masks.npz", allow_pickle=False) as archive:
        masks = {key: set(map(tuple, archive[key])) for key in ROLES}
    before = load_json(p / "component_material_before.json")
    after = load_json(p / "component_material_after.json")
    state = states[selection].to_mock_world().blocks
    material_tiles = [("Publisher reference", reference), ("Same view before", previews["Baseline", "isometric"]),
                      ("Same view after", previews[selection, "isometric"])]
    for role, mask in masks.items():
        if not mask:
            continue
        for label, blocks in (("Before", initial), ("After", state)):
            crop = tiles / f"{role}_{label}.png"
            material_crop(base, blocks, mask, colors, crop)
            material_tiles.append((f"{role} | {label}", crop))
        pic = tiles / f"{role}_histogram.png"
        hist_a, hist_b = before[role]["materials"], after[role]["materials"]
        table(pic, role, ("Minecraft base state", "Before", "After"),
              [(k.replace("minecraft:", ""), hist_a.get(k, 0), hist_b.get(k, 0)) for k in sorted(set(hist_a) | set(hist_b))])
        material_tiles.append(("Exact validated-mask histogram", pic))
    montage(material_tiles, output / "component_material_comparison.png", 3, 410, 305)
    sam_name = next((n for n in given if "SAM" in n), None)
    if sam_name:
        p = given[sam_name]
        reg = load_json(p / "sam_region_registry.json")
        util = load_json(p / "sam_region_utilization.json")
        ground = Path("outputs/grounding/demo-building/agent-v2-auto-v1")
        masks = {}
        for entry in load_json(ground / "grounding_manifest.json")["regions"]:
            with np.load(ground / entry["coordinates"], allow_pickle=False) as archive:
                masks[entry["region_id"]] = archive["coordinates"]
        sampanels = []
        for start in (0, 6):
            subset = dict(list(masks.items())[start:start+6])
            for view in ("isometric", "back"):
                pic = tiles / f"sam_{view}_{start}.png"
                render_view(base, view, pic, colors, masks=subset)
                sampanels.append((f"{view} | registered regions {start+1}-{start+len(subset)}", pic))
        records = load_json(p / "component_region_provenance.json")
        actual = {tuple(r["xyz"]): [27, 166, 155] if r["basis"] != "geometry_only" else [224, 83, 49] for r in records}
        pic = tiles / "sam_edit_basis.png"
        render_view(states[sam_name], "isometric", pic, colors, diff=actual or {(-1, -1, -1): []})
        sampanels.append(("Teal SAM agreement | red geometry only", pic))
        pic = tiles / "sam_all_regions.png"
        table(pic, "Every verified SAM region", ("Region", "Voxels", "Group(s)", "Edited overlap", "Inspected"),
              [(key, data["voxels"], ", ".join(data["groups"]), util[key]["contributed_edited_voxels"],
                "yes" if util[key]["inspected"] else "no") for key, data in reg.items()])
        montage([*sampanels, ("Full SAM registry", pic), ("SAM build", previews[sam_name, "isometric"])],
                output / "sam_component_utilization.png", 2, 560, 425)
    write_json(output / "run_index.json", {name: str(p) for name, p in runs.items()})
    write_json(output / "offline_verification.json", checks)
    write_json(output / "component_comparison_metrics.json", evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--run", action="append", nargs=2, required=True, metavar=("LABEL", "PATH"))
    args = parser.parse_args()
    render(args.output, {name: Path(path) for name, path in args.run}, args.reference)

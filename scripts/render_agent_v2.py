"""Render matched V1/V2 views, final voxel diffs and grounding diagnostics."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.experiments.artifacts import load_json, sha256_file, write_json
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData

VIEWS = ("front", "right", "top", "isometric")


def audit_sam_visibility(root, output):
    manifest = load_json(root / "grounding_manifest.json")
    views = load_json(root / "views.json")
    prompts = load_json(root / "prompt_provenance.json")
    actual = {r["geometry_candidate_id"]: r for r in manifest["regions"]}
    project_visibility = {}
    with np.load(root / "prompt_candidates.npz", allow_pickle=False) as archive:
        targets = {key: archive[key] for key in archive.files}
    for name, view in views["views"].items():
        with np.load(root / view["visible_voxels"], allow_pickle=False) as archive:
            project_visibility[name] = set(np.unique(archive["block_index"]))
    visible = set().union(*project_visibility.values())
    rows = {}
    for key, target in targets.items():
        prompted = [project_visibility[row["view_id"]] for row in prompts["records"].values()
                    if row["geometry_candidate_id"] == key]
        available = set().union(*prompted)
        candidates = set(target)
        record = actual.get(key, {})
        rows[key] = {"candidate_voxels": len(candidates), "occluded_in_all_sampled_views": len(candidates-visible),
                     "visible_only_in_unprompted_views": len((candidates & visible)-available),
                     "directly_supported": record.get("direct_voxels", 0),
                     "one_valid_view_retained": record.get("single_view_voxels", 0),
                     "multiple_positive_views_retained": record.get("multi_view_supported_voxels", 0),
                     "low_support": record.get("low_support_voxels", 0),
                     "geometry_expanded": record.get("expanded_voxels", 0)}
    write_json(output / "sam_visibility_audit.json", rows)


def paint_section(grid, title, path, colors=None):
    values = grid[:, :, grid.shape[2] // 2].T[::-1]
    image = Image.new("RGB", (540, 420), "#f0f3f8")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), title, fill="#152438")
    rgb = np.empty((*values.shape, 3), dtype=np.uint8)
    rgb[:] = [230, 234, 238]
    rgb[values] = colors or [50, 88, 113]
    section = Image.fromarray(rgb)
    section.thumbnail((500, 345))
    factor = max(1, min(490//section.width, 345//section.height))
    section = section.resize((section.width*factor, section.height*factor), Image.Resampling.NEAREST)
    image.paste(section, (24, 55))
    draw.text((24, 397), f"Middle Z section, highlighted cells in entire volume: {grid.sum()}", fill="#152438")
    image.save(path)


def paint_edit_coordinates(changed, removed, path):
    image = Image.new("RGB", (860, 650), "#f0f3f8")
    draw = ImageDraw.Draw(image)
    draw.text((25, 22), "Committed coordinate projections | X/Y, X/Z and Z/Y", fill="#152438")
    draw.text((25, 47), "Red material, green added, magenta removed, blue functional", fill="#152438")
    cells = {**changed, **removed}
    if cells:
        points = np.asarray(list(cells))
        low = points.min(axis=0)
        for n, (a, b, name) in enumerate(((0, 1, "X / Y"), (0, 2, "X / Z"), (2, 1, "Z / Y"))):
            left, bottom = 26 + (n % 2) * 425, 320 + (n // 2) * 263
            scale = min(28, 190 / max(1, np.ptp(points[:, b])+1), 390 / max(1, np.ptp(points[:, a])+1))
            draw.text((left, bottom-225), name, fill="#152438")
            for p, color in cells.items():
                x, y = left+(p[a]-low[a])*scale, bottom-(p[b]-low[b])*scale
                draw.rectangle((x, y-scale, x+scale-1, y-1), fill=tuple(color))
    image.save(path)


def produce(output, prior_index, selected, runs, sam, grounding, reference):
    stored = load_json(prior_index)
    profile_names = ("Luna", "Terra", "Sol")
    index = {"Baseline": Path(stored["Baseline"]), **dict(zip(profile_names, runs, strict=True)), "V2 + MobileSAM": sam}
    identity = stored["initial_block_data_sha256"]
    for run in index.values():
        if load_json(run / "metrics.json")["initial_block_data_sha256"] != identity:
            raise ValueError("Incomparable initial BlockData.")
        if load_json(run / "status.json")["status"] != "completed":
            raise ValueError("Report needs completed run folders.")
    for path, digest in load_json(output / "prior_artifact_hashes.json").items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("A preserved V1 run artifact changed.")
    tiles = output / "tiles"
    tiles.mkdir(exist_ok=False)
    initial = BlockData.load_npz(index["Baseline"] / "block_data.npz")
    colors = load_json(index["Baseline"] / "run_config.json")["initial_identity"]["palette"]["rgb"]
    panels = {}
    for label, path in index.items():
        data = BlockData.load_npz(path / "block_data.npz")
        for view in VIEWS:
            file = tiles / f"{label.replace(' ', '_')}_{view}.png"
            render_view(data, view, file, colors)
            panels[label, view] = file
    montage([(f"{name} | {view}", panels[name, view]) for view in VIEWS for name in ("Baseline", *profile_names)],
            output / "gpt_v2_comparison.png", 4, 320, 230)
    names = {"V1 LLM": Path(stored[selected]), "V1 + MobileSAM": Path(stored["Luna + MobileSAM"])}
    for name, p in names.items():
        image = tiles / f"{name.replace(' ', '_')}.png"
        render_view(BlockData.load_npz(p / "block_data.npz"), "isometric", image, colors)
        panels[name, "isometric"] = image
    montage([("Publisher reference", reference), ("Baseline", panels["Baseline", "isometric"]),
             ("V1 LLM", panels["V1 LLM", "isometric"]), (f"{selected} V2", panels[selected, "isometric"]),
             ("V1 + MobileSAM", panels["V1 + MobileSAM", "isometric"]),
             ("V2 + MobileSAM", panels["V2 + MobileSAM", "isometric"])],
            output / "agent_v1_v2_comparison.png", 3, 440, 330)
    diff_panels = []
    function_panels = []
    interior_panels = []
    visible_views = {}
    for path in (grounding / "renders").glob("*.pixels.npz"):
        with np.load(path, allow_pickle=False) as archive:
            visible_views[path.name.split(".")[0]] = set(np.unique(archive["block_index"]))
    for name in (*profile_names, "V2 + MobileSAM"):
        run = index[name]
        diff = load_json(run / "edit_diff.json")
        after = BlockData.load_npz(run / "block_data.npz")
        changed = {}
        for key, rgb in (("material_changes", [200, 70, 52]), ("added", [44, 143, 88])):
            changed.update({tuple(p): rgb for p in diff[key]})
        removed = {tuple(p): [180, 72, 161] for p in diff["removed"]}
        function = load_json(run / "functional_block_states.json")["regions"]
        for item in function:
            changed.update({tuple(row["xyz"]): [16, 107, 185] for row in item["blocks"] if row["state"]})
        edits = {1 + np.ravel_multi_index(p, initial.dimensions) for p in changed}
        best_view = max(visible_views, key=lambda name: (len(visible_views[name] & edits), name == "front"))
        for view in (best_view, "front" if best_view == "isometric" else "isometric"):
            diff_file = tiles / f"diff_{len(diff_panels):02d}.png"
            render_view(after, view, diff_file, colors, diff=changed or {(-1, -1, -1): []})
            diff_panels.append((f"{name} | {view} | {len(diff['material_changes'])} state changes, {len(diff['added'])} added",
                                diff_file))
            if removed:
                before_file = tiles / f"removed_{len(diff_panels):02d}.png"
                render_view(initial, view, before_file, colors, diff=removed)
                diff_panels.append((f"{name} | {view} | {len(removed)} removed", before_file))
        edit_footprint = tiles / f"edit_coordinates_{len(diff_panels):02d}.png"
        paint_edit_coordinates(changed, removed, edit_footprint)
        diff_panels.append((f"{name} | All committed coordinates", edit_footprint))
        if name not in (selected, "V2 + MobileSAM"):
            continue
        if (run / "functional_details.png").is_file():
            function_panels.append((f"{name} | Validated functional edits", run / "functional_details.png"))
        else:
            with np.load(run / "region_masks.npz", allow_pickle=False) as archive:
                apertures = {key: archive[key] for key in archive.files if key[:1] in ("W", "D")}
            a = tiles / f"functional_{len(function_panels)}.png"
            render_view(after, "front", a, colors, masks=apertures)
            function_panels.append((f"{name} | Opening hypotheses unresolved or unchanged", a))
        with np.load(run / "observation_maps.npz", allow_pickle=False) as maps:
            sections = {label: maps[key] for label, key in (
                ("Occupancy", "original_occupancy"), ("Virtual envelope", "virtual_envelope"),
                ("Uncertain boundary", "uncertain"), ("Verified interior core", "interior"),
                ("Protected exterior", "protected"), ("Proposed removal", "proposed_removal"),
                ("Supported floor candidates", "supported_floor_candidates"))}
        actual = np.zeros(initial.dimensions, dtype=bool)
        for pos in diff["removed"]:
            actual[tuple(pos)] = True
        sections["Actual removals"] = actual
        for label, grid in sections.items():
            file = tiles / f"interior_{len(interior_panels)}.png"
            paint_section(grid, label, file)
            interior_panels.append((f"{name} | {label}", file))
        interior_panels.append((f"{name} | Protected footprint and route if available", run / "protected_interior_navigation.png"))
    montage(diff_panels, output / "actual_edit_diff.png", 3, 420, 310)
    montage(function_panels, output / "functional_block_v2_comparison.png", 2, 465, 350)
    montage(interior_panels, output / "interior_v2_comparison.png", 3, 360, 270)
    inference = load_json(grounding / "segmentation.json")
    manifest = load_json(grounding / "grounding_manifest.json")
    audit_sam_visibility(grounding, output)
    projections = []
    for view in (v for v in ("front", "back", "isometric", "top") if any(r["view"] == v for r in inference["masks"])):
        row = max((r for r in inference["masks"] if r["view"] == view), key=lambda r: r["mask_pixels"])
        projections.extend(((f"{view} | registered voxel view", grounding / "renders" / f"{view}.png"),
                            (f"{row['label']} | automatic box and points", grounding / "prompts" / f"{view}_{row['label']}.png"),
                            (f"{row['label']} | actual MobileSAM mask", grounding / row["overlay"])))
    samples = {}
    for row in manifest["regions"]:
        if row["label"] not in samples:
            with np.load(grounding / row["coordinates"], allow_pickle=False) as archive:
                samples[row["label"]] = archive["direct_coordinates"]
    lifted = tiles / "direct_sam.png"
    render_view(initial, "isometric", lifted, colors, masks=samples)
    projections.extend((("Direct visible support | expansion disabled", lifted),
                        ("Final edited MobileSAM condition", panels["V2 + MobileSAM", "isometric"]),
                        ("Final actual diff | red material, green added, blue functional", diff_panels[-1][1])))
    montage(projections, output / "sam_auto_grounding_comparison.png", 3, 400, 295)
    write_json(output / "run_index.json", {**{k: str(v) for k, v in index.items()}, "selected": selected,
                                          "initial_block_data_sha256": identity, "grounding": str(grounding)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior-index", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--selected", choices=("Luna", "Terra", "Sol"), required=True)
    parser.add_argument("--runs", type=Path, nargs=3, required=True, help="Luna, Terra, Sol in that order.")
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--grounding", required=True, type=Path)
    args = parser.parse_args()
    produce(args.output, args.prior_index, args.selected, args.runs, args.sam, args.grounding, args.reference)

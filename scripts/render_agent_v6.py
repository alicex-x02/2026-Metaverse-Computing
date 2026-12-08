"""Validate sealed V6 experiments and render the paired material and coverage report."""

import argparse
from collections import Counter, defaultdict
from math import log2
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.render_agent_v4 import text_card
from scripts.render_agent_v5 import plt
from scripts.run_agent_v6 import REPORT
from src.agents.grounding.canonicalization_v6 import array_mask, local_states
from src.agents.material_registry_v6 import ROLES, inputs
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, read_schematic

VIEWS = ("front", "back", "left", "right", "top", "isometric")
TITLES = {"main_wall": "Main wall", "main_roof": "Main roof", "raised_wall": "Tower wall",
          "raised_roof": "Spire", "foundation": "Foundation"}


def masks(path, field=None):
    with np.load(path, allow_pickle=False) as data:
        if field:
            return data[field]
        return {key: data[key] for key in data.files}


def state(path):
    return BlockData.load_npz(path / "block_data.npz")


def check_run(root, source):
    final, best = (load_json(root / name) for name in ("final_checkpoint.json", "best_checkpoint.json"))
    chain = resume_chain(Path(final["path"]), final["identity"])
    previous = local_states(source.data)
    assert sha256_file(root / "block_data.npz") == best["output_sha256"]
    assert local_states(read_schematic(root / "building.schem")) == local_states(state(Path(best["path"])))
    for manifest in chain:
        folder = Path(manifest["path"])
        current = local_states(state(folder))
        assert previous.keys() == current.keys()
        delta = {point: (before, current[point]) for point, before in previous.items() if current[point] != before}
        assert delta == {tuple(row["xyz"]): (row["before"], row["after"])
                         for row in load_json(folder / "actual_edit_diff.json")}
        protected = set(map(tuple, np.argwhere(np.logical_or.reduce(list(masks(folder / "protected_masks.npz").values())))))
        assert protected.isdisjoint(delta)
        previous = current
    return chain


def image_builder(tiles, palette):
    def view(key, data, camera, **kwargs):
        dest = tiles / f"{key}-{camera}.png"
        if not dest.is_file():
            render_view(data, camera, dest, palette, **kwargs)
        return dest
    return view


def overlay(masks_by_role):
    return {TITLES.get(key, key): np.argwhere(value) for key, value in masks_by_role.items()}


def crop_comparison(role, target, before, after, destination):
    with np.load(before.with_suffix(".pixels.npz"), allow_pickle=False) as archive:
        visible = archive["block_index"]
    codes = np.flatnonzero(target.ravel()) + 1
    y, x = np.where(np.isin(visible, codes))
    if not len(x):
        return None
    area = (max(0, int(x.min()) - 18), max(0, int(y.min()) - 18),
            min(visible.shape[1], int(x.max()) + 19), min(visible.shape[0], int(y.max()) + 19))
    result = []
    for tag, path in (("Before", before), ("After", after)):
        tile = destination / f"detail-{role}-{tag}.png"
        with Image.open(path) as image:
            image.crop(area).save(tile)
        result.append((f"{TITLES[role]} | {tag}", tile))
    return result


def histograms(output, roots, views):
    figure, axes = plt.subplots(len(ROLES), 1, figsize=(10, 10), layout="constrained")
    final = {name: load_json(root / "material_histograms.json") for name, root in roots.items()}
    for role, axis in zip(ROLES, axes, strict=True):
        frozen = masks(roots["V6 Boxes"] / "frozen_evaluation_masks.npz", role)
        cells = list(map(tuple, np.argwhere(frozen).tolist()))
        counts = {name: defaultdict(int) for name in views}
        for name, data in views.items():
            blocks = local_states(data)
            for cell in cells:
                counts[name][blocks[cell]] += 1
        keys = sorted(set().union(*(bins.keys() for bins in counts.values())))
        positions = np.arange(len(counts))
        offset = np.zeros(len(counts), dtype=int)
        for material in keys:
            values = np.array([counts[name][material] for name in counts])
            axis.barh(positions, values, left=offset, label=material.replace("minecraft:", ""))
            offset += values
        axis.set_yticks(positions, tuple(counts))
        after = final["V6 Boxes"][role]["consistency"]
        status = "deferred" if after is None else f"validated consistency {after:.1%}"
        axis.set_title(f"{TITLES[role]} | frozen occupancy proxy | {status}", loc="left")
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, loc="lower right", fontsize=6, ncol=4)
    figure.savefig(output / "component_material_histograms.png", dpi=145)
    plt.close(figure)


def evaluate_frozen(root, builds):
    frozen = masks(root / "frozen_evaluation_masks.npz")
    registry = load_json(root / "canonical_material_registry.json")["components"]
    result = {}
    for name, data in builds.items():
        world = local_states(data)
        roles = {}
        for role, mask in frozen.items():
            block = registry.get(role, {}).get("canonical_block")
            points = list(map(tuple, np.argwhere(mask).tolist()))
            counts = Counter(world[p] for p in points)
            total = len(points)
            roles[role] = {"histogram": dict(counts), "canonical": counts[block] if block else None,
                           "unique": len(counts), "canonical_ratio": counts[block] / total if total and block else None,
                           "entropy_bits": -sum((n / total) * log2(n / total) for n in counts.values()) if total else None,
                           "proxy_size": total}
        result[name] = roles
    return result


def report(roots, output):
    output.mkdir(parents=True, exist_ok=True)
    tiles = output / "tiles"
    tiles.mkdir(exist_ok=True)
    source = inputs()
    base = source.data
    chains = {name: check_run(path, source) for name, path in roots.items()}
    assert len({sha256_file(root / "canonical_material_registry.json") for root in roots.values()}) == 1
    view = image_builder(tiles, source.render_palette)
    finished = {name: state(root) for name, root in roots.items()}
    boxes, sam = roots["V6 Boxes"], roots["V6 MobileSAM"]
    boxes_data = finished["V6 Boxes"]
    seed = masks(boxes / "initial_component_masks.npz")
    complete = masks(boxes / "completed_component_masks.npz")
    unresolved = masks(boxes / "unresolved_voxels.npz", "exterior")
    protected = np.logical_or.reduce(list(masks(boxes / "protected_masks.npz").values()))
    segment = [("Publisher reference | pose unavailable", source.reference),
               ("Original block geometry", view("baseline", base, "isometric")),
               ("Initial V6 seeds", view("initial-masks", base, "isometric", masks=overlay(seed))),
               ("Completed V6 Boxes masks", view("completed-masks", base, "isometric", masks=overlay(complete))),
               ("Unresolved occupied exterior", view("unresolved", base, "isometric", masks=overlay({"Unresolved": unresolved}))),
               ("Protected blocks", view("protected", base, "isometric", masks=overlay({"Protected": protected})))]
    montage(segment, output / "component_segmentation.png", 3, 440, 340)
    first = Path(chains["V6 Boxes"][1]["path"])
    pair = [("Before", view("baseline", base, "front")),
            ("Seed-only", view("seed", finished["V6 Seed-only"], "front")),
            ("First completed mask", view("first-completion", state(Path(chains["V6 Boxes"][2]["path"])), "front")),
            ("Selected canonical result", view("boxes", boxes_data, "front"))]
    montage(pair, output / "material_canonicalization.png", 2, 540, 365)
    initially = {tuple(cell) for row in load_json(first / "residual_material_report.json")["before"].values() for cell in row["cells"]}
    after_first = {tuple(cell) for row in load_json(first / "residual_material_report.json")["after"].values() for cell in row["cells"]}
    seeded = np.logical_or.reduce(list(seed.values()))
    completed = np.logical_or.reduce(list(complete.values()))
    shape = base.dimensions
    cumulative = local_states(boxes_data)
    first_states = local_states(state(first))
    actual = {cell for cell in first_states if first_states[cell] != cumulative[cell]}
    empty = np.zeros(shape, dtype=bool)
    residual = [("Baseline noncanonical candidates", array_mask(shape, initially)),
                ("Candidate noise after the seed edit", array_mask(shape, after_first)),
                ("Newly assigned evidence", completed & ~seeded),
                ("Actual corrections after seeds", array_mask(shape, actual)),
                ("Remaining unresolved surface", unresolved)]
    montage([(label, view(f"residue-{i}", base if i < 2 else boxes_data, "isometric",
                         masks=overlay({"Highlighted": mask}))) for i, (label, mask) in enumerate(residual)],
            output / "residual_cleanup.png", 3, 430, 320)
    stages = [(f"{name} | actual r{item['number']} | {item['status']}", Path(item["path"]) / "isometric.png")
              for name, chain in chains.items() for item in chain]
    montage(stages, output / "refinement_trajectory.png", 4, 390, 285)
    registered = defaultdict(lambda: empty.copy())
    for item in chains["V6 MobileSAM"]:
        for key, mask in masks(Path(item["path"]) / "provenance_masks.npz").items():
            registered[key.partition("_")[0]] |= mask
    sam_final = np.logical_or.reduce(list(masks(sam / "completed_component_masks.npz").values()))
    sam_summary = [("Geometry-only compared with SAM support", completed & ~registered["sam"]),
                   ("Registered SAM-supported cells", registered["sam"]),
                   ("SAM and geometry agreement", registered["sam"] & (registered["geometry"] | seeded)),
                   ("Independently accepted SAM additions", registered["independent"]),
                   ("Final additional coverage vs Boxes", sam_final & ~completed)]
    montage([(label, view(f"sam-{i}", finished["V6 MobileSAM"], "isometric", masks=overlay({"Highlighted": mask})))
             for i, (label, mask) in enumerate(sam_summary)], output / "sam_contribution.png", 3, 430, 320)
    prior_index = load_json(Path("outputs/reports/agent-v4/focused/run_index.json"))["runs"]
    v5 = load_json(Path("outputs/reports/agent-v5/run_index.json"))
    m16 = load_json(Path("outputs/reports/m16-astra/run_index.json"))
    comparisons = {"Baseline": base, "V3 geometry": state(Path(prior_index["V3 geometry"])),
                   "Luna V5 Boxes": state(Path(v5["V5 boxes"]) / "final"),
                   "Astra V5 Boxes": state(Path(m16["Astra Boxes"]) / "final"), **finished}
    absent = text_card(tiles / "publisher-no-registered-view.png", "Publisher camera unavailable",
                       ["The dataset provides one unregistered reference image."])
    grid = []
    for camera in VIEWS:
        grid.append((f"Publisher | {camera}", source.reference if camera == "isometric" else absent))
        grid.extend((f"{name} | {camera}", view(name, data, camera)) for name, data in comparisons.items())
    montage(grid, output / "final_comparison.png", 8, 430, 315)
    zoom = []
    for role in ROLES:
        target = masks(boxes / "frozen_evaluation_masks.npz", role)
        cameras = ("top", "isometric", "back", "front", "left", "right")
        for camera in cameras if role.endswith("roof") else cameras[2:]:
            pair = crop_comparison(role, target, view("Baseline", base, camera), view("V6 Boxes", boxes_data, camera), tiles)
            if pair:
                zoom.extend(pair)
                break
    montage(zoom, output / "detailed_surface_comparison.png", 2, 515, 230)
    histograms(output, roots, {"Baseline": base, **finished})
    deployment = []
    for name, root in roots.items():
        info = load_json(root / "run_config.json")
        deployment.append({"label": name, "scene_id": info["scene_id"], "agent_version": "v6", "resolution": 64,
                           "method": info["method"], "model": info["actual_model_id"], "run_id": info["run_id"],
                           "block_data": str(root / "block_data.npz"), "schematic": str(root / "building.schem"),
                           "block_data_sha256": sha256_file(root / "block_data.npz"), "minecraft": "not_tested"})
    write_json(output / "run_index.json", {name: str(path) for name, path in roots.items()})
    write_json(output / "deployment_index.json", deployment)
    write_json(output / "frozen_material_comparison.json", evaluate_frozen(boxes, comparisons))
    write_json(output / "comparison_metrics.json", {name: {
        "metrics": load_json(root / "metrics.json"), "stopping": load_json(root / "stopping_report.json"),
        "histograms": load_json(root / "material_histograms.json"), "iterations": load_json(root / "iteration_metrics.json")}
        for name, root in roots.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("seed", "boxes", "sam"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    report({"V6 Seed-only": args.seed, "V6 Boxes": args.boxes, "V6 MobileSAM": args.sam}, args.output)

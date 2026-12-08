"""Render the M-18 diagnostics and verify all selected ablation exports."""

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.render_agent_v4 import text_card
from scripts.render_agent_v5 import plt
from scripts.run_agent_v61 import CONFIG, REPORT, loaded
from src.agents.canonicalization_agent_v61 import measure, read_masks
from src.agents.grounding.canonicalization_v6 import local_states
from src.agents.observation.registered_v5 import CAMERAS
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.deployment import local_runs

ABLAT = {"Geometry Only": "geometry-only", "Material Only": "material-only", "Full": "full"}
VIEWS = ("front", "back", "left", "right", "isometric", "opposite_isometric")


def latest(report):
    result = {}
    for name, variant in ABLAT.items():
        candidates = [root for root in (report/"runs").glob(f"m18-v61-{variant}-*") if (root/"status.json").is_file()]
        result[name] = max(candidates)
    return result


def preview(tiles, palette):
    def view(label, data, camera, mask=None):
        target = tiles/f"{label}-{camera}.png"
        render_view(data, camera, target, palette,
                    masks={key: np.argwhere(value) for key,value in mask.items()} if mask else None,
                    direction=CAMERAS[camera])
        return target
    return view


def crop(path, area, save):
    with Image.open(path) as image:
        image.crop(area).save(save)
    return save


def tower_tiles(view, tiles, before, after, full, roof):
    regions = read_masks(full/"revised_component_masks.npz")
    old = read_masks(full/"original_v6_component_masks.npz")
    guides = {
        "New roof": regions["raised_roof"] & ~old["raised_roof"] & ~old["raised_wall"],
        "Wall to roof": regions["raised_roof"] & old["raised_wall"],
        "Roof to wall": regions["raised_wall"] & old["raised_roof"],
        "Apex hold": roof.apex,
        "Unresolved": read_masks(full/"unresolved_voxels.npz")["transition"],
    }
    boundary, colors = [], []
    eligible = (roof.candidate | roof.apex | roof.transition | regions["raised_roof"])
    codes = np.flatnonzero(eligible) + 1
    for camera in VIEWS:
        images = (view("old-tower-mask", before, camera, {"Tower wall": old["raised_wall"], "Spire": old["raised_roof"]}),
                  view("new-tower-overlay", after, camera, guides),
                  view("tower-before", before, camera),
                  view("tower-after", after, camera))
        with np.load(images[2].with_suffix(".pixels.npz"), allow_pickle=False) as pixels:
            mapping = pixels["block_index"]
        y, x = np.where(np.isin(mapping, codes))
        area = (max(0, int(x.min())-16), max(0, int(y.min())-16),
                min(mapping.shape[1], int(x.max())+17), min(mapping.shape[0], int(y.max())+17))
        for label, path in zip(("V6", "V6.1 boundary", "V6 material", "V6.1 material"), images, strict=True):
            item = (f"{camera} | {label}", crop(path, area, tiles/f"crop-{path.name}"))
            (colors if label.endswith("material") else boundary).append(item)
    montage(boundary, REPORT/"tower_roof_boundary_comparison.png", 2, 385, 315)
    montage(colors, REPORT/"spire_detail_before_after.png", 2, 385, 315)


def section_figure(roof, output):
    height = np.array([row["y"] for row in roof.sections])
    area = np.array([row["area"] for row in roof.sections])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    axes[0,0].imshow(roof.footprint.T, origin="lower", cmap="Greys")
    axes[0,0].set_title("Seed-derived tower footprint")
    axis = axes[0,1]
    axis.plot(area, height, color="#527c99")
    if roof.onset is not None:
        axis.axhline(roof.onset, color="#ad473f", label=f"Onset Y={roof.onset}")
        axis.legend(fontsize=8)
    axis.set(xlabel="Occupied cross-sectional area", ylabel="Height (Y)")
    levels = np.flatnonzero(area)
    samples = [int(max(levels[0], roof.onset-5)), roof.onset, roof.onset+7, int(levels[-1]-3)]
    for ax, y in zip((axes[0,2], *axes[1]), samples, strict=True):
        section = roof.sections[y]
        ext = np.asarray(section["contour_xz"])
        if len(ext):
            ax.scatter(ext[:,0], ext[:,1], color="#6f879e", s=10, label="Exterior contour")
        for data, label, color in ((roof.slope, "Slope", "#f08559"), (roof.seed, "Seed", "#3264a2"),
                                   (roof.candidate, "Candidate", "#39a883")):
            pts = np.argwhere(data[:,y,:])
            if len(pts):
                ax.scatter(pts[:,0], pts[:,1], s=20 if label == "Slope" else 7, label=label, color=color, alpha=.75)
        ax.set_title(f"Y={y} | {section['area']} occupied")
        ax.set(xlim=(0, roof.footprint.shape[0]), ylim=(0, roof.footprint.shape[1]))
        if len(ext):
            ax.legend(fontsize=6, loc="upper right")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def verify(root, source, base):
    last = load_json(root/"final_checkpoint.json")
    best = load_json(root/"best_checkpoint.json")
    chain = resume_chain(Path(last["path"]), last["identity"])
    assert sha256_file(root/"block_data.npz") == best["output_sha256"]
    before = local_states(base)
    blocked = np.logical_or.reduce(list(read_masks(root/"protected_masks.npz").values()))
    for item in chain:
        folder = Path(item["path"])
        after = local_states(BlockData.load_npz(folder/"block_data.npz"))
        assert before.keys() == after.keys() and len(after) == source.opts["occupied_count"]
        diff = {p: (value, after[p]) for p, value in before.items() if after[p] != value}
        assert not any(blocked[p] for p in diff)
        assert diff == {tuple(row["xyz"]): (row["before"], row["after"])
                        for row in load_json(folder/"actual_edit_diff.json")}
        before = after
    assert local_states(BlockData.load_npz(root/"block_data.npz")) == local_states(read_schematic(root/"building.schem"))
    return chain


def coverage_plot(metrics):
    roles = ("main_wall", "main_roof", "raised_wall", "raised_roof", "foundation")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for scope, title, ax in zip(("historical", "revised"), ("Historical frozen envelope", "V6.1 revised envelope"), axes, strict=True):
        pos = np.arange(len(roles))
        for i, (name, stats) in enumerate(metrics.items()):
            rows = stats[scope]
            ax.bar(pos+(i-1.5)*.2, [100*rows[role]["coverage"] for role in roles], .2, label=name)
        ax.set_xticks(pos, [k.replace("_", " ") for k in roles], rotation=22)
        ax.set(ylabel="Same-owner candidate coverage (%)", title=title, ylim=(0, 107))
    axes[0].legend(fontsize=7, loc="lower left")
    fig.savefig(REPORT/"component_coverage_comparison.png", dpi=155)
    plt.close(fig)


def main():
    source, history, old, frozen, _domains, roof = loaded(read_yaml(CONFIG))
    tiles = REPORT/"tiles"
    tiles.mkdir(exist_ok=True)
    roots = latest(REPORT)
    chains = {name: verify(path, source, source.data) for name, path in roots.items()}
    new = {name: BlockData.load_npz(path/"block_data.npz") for name,path in roots.items()}
    data = BlockData.load_npz(history/"block_data.npz")
    full = roots["Full"]
    view = preview(tiles, source.render_palette)
    revised = read_masks(full/"revised_component_masks.npz")
    unresolved = read_masks(full/"unresolved_voxels.npz")
    first = [("Publisher | unregistered", source.reference), ("Baseline", view("baseline", source.data, "isometric")),
             ("V6 component labels", view("old-components", data, "isometric", old)),
             ("V6.1 hierarchical labels", view("new-components", new["Full"], "isometric", revised)),
             ("Main roof, spire and tower", view("roof-components", new["Full"], "opposite_isometric",
              {k: revised[k] for k in ("main_roof", "raised_wall", "raised_roof", "foundation")})),
             ("Unresolved exterior and boundary", view("unresolved", new["Full"], "isometric",
              {"Exterior": unresolved["exterior"], "Transition": unresolved["transition"]}))]
    montage(first, REPORT/"hierarchical_component_segmentation.png", 3, 440, 325)
    section_figure(roof, REPORT/"steep_roof_geometry_analysis.png")
    tower_tiles(view, tiles, data, new["Full"], full, roof)
    evidence = load_json(REPORT/"shared/material_candidate_analysis.json")
    selected = load_json(REPORT/"shared/canonical_material_registry.json")["decision"]["shared_material"]
    material = [(role.replace("_", " "), Path(item["file"])) for role, item in evidence["reference_regions"].items()]
    for name, row in evidence["candidates"].items():
        status = " | selected" if name == selected else ""
        value = row["delta_e_76"]
        material.append((f"{name.split(':')[-1]}{status} | dE {value['main_roof']}/{value['raised_roof']}", Path(row["file"])))
    montage(material, REPORT/"roof_material_candidates.png", 4, 360, 215)
    montage([("Publisher", source.reference), *((label, view(label, build, "isometric"))
              for label, build in {"Historical V6": data, "Material Only": new["Material Only"],
                                   "Geometry Only": new["Geometry Only"], "Full": new["Full"]}.items())],
            REPORT/"roof_material_harmonization.png", 3, 435, 320)
    differences = np.zeros(source.data.dimensions, bool)
    for row in load_json(full/"actual_edit_diff.json"):
        differences[tuple(row["xyz"])] = True
    residuals = {"V6 unresolved spire": frozen["raised_roof"] & ~old["raised_roof"],
                 "Newly assigned roof": revised["raised_roof"] & ~old["raised_roof"],
                 "Actual edits vs Baseline": differences,
                 "Unresolved revised spire": unresolved["spire"],
                 "Foundation residual candidates": frozen["foundation"] & ~revised["foundation"]}
    montage([(label, view(f"residue-{i}", new["Full"], "opposite_isometric", {"Highlighted": mask}))
             for i, (label, mask) in enumerate(residuals.items())], REPORT/"residual_cleanup_v6_1.png", 3, 420, 310)
    montage([(f"{name} | round {row['number']} | {row['status']}", Path(row["path"])/"isometric.png")
             for name, chain in chains.items() for row in chain], REPORT/"refinement_trajectory.png", 4, 405, 290)
    metrics = {name: load_json(path/"metrics.json") for name,path in roots.items()}
    revised_domain = {**frozen, "raised_roof": roof.candidate, "raised_wall": (frozen["raised_wall"] & ~roof.candidate) | roof.wall}
    old_materials = {key: row["canonical_block"] for key,row in load_json(history/"canonical_material_registry.json")["components"].items()}
    metrics = {"V6 Boxes": {"historical": measure(data, old, frozen, old_materials),
                            "revised": measure(data, old, revised_domain, old_materials)}, **metrics}
    coverage_plot(metrics)
    prior = load_json(Path("outputs/reports/agent-v4/focused/run_index.json"))["runs"]
    v5 = load_json(Path("outputs/reports/agent-v5/run_index.json"))
    astra = load_json(Path("outputs/reports/m16-astra/run_index.json"))
    v6 = load_json(Path("outputs/reports/agent-v6/run_index.json"))
    prior_builds = {"Baseline": source.baseline, "V3": Path(prior["V3 geometry"])/"block_data.npz",
                    "Luna V5": Path(v5["V5 boxes"])/"final/block_data.npz",
                    "Astra V5": Path(astra["Astra Boxes"])/"final/block_data.npz",
                    **{key: Path(value)/"block_data.npz" for key, value in v6.items()}}
    builds = {**{key: BlockData.load_npz(value) for key,value in prior_builds.items()},
              **{f"V6.1 {key}": value for key,value in new.items()}}
    blank = text_card(tiles/"no-registered-reference.png", "Publisher comparison unavailable",
                      ["One publisher image, unregistered camera."])
    combined = []
    for angle in ("front", "back", "isometric"):
        combined.append(("Publisher reference", source.reference if angle == "isometric" else blank))
        combined.extend((f"{key} | {angle}", view(key, value, angle)) for key,value in builds.items())
    montage(combined, REPORT/"final_comparison.png", 11, 350, 295)
    index = {f"V6.1 {name}": str(path) for name,path in roots.items()}
    write_json(REPORT/"run_index.json", index)
    deployed = local_runs({"scene": "demo-building", "resolution": 64,
                          "conditions": {key: ("agent-v6-1", key) for key in index}})
    write_json(REPORT/"deployment_index.json", list(deployed.values()))
    write_json(REPORT/"comparison_metrics.json", metrics)


if __name__ == "__main__":
    main()

"""Render material retrieval and frozen geometry comparisons from local artifacts."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.render_agent_v4 import text_card
from scripts.render_agent_v5 import plt
from scripts.run_agent_v62 import CONFIG, REPORT, label
from src.agents.frozen_material_agent_v62 import loaded
from src.agents.material_retrieval_v62 import face_appearance, swatch
from src.agents.observation.registered_v5 import CAMERAS
from src.experiments.artifacts import load_json, write_json
from src.experiments.registry import read_yaml
from src.geometry.editing_preview import montage, render_view
from src.minecraft.block_data import BlockData, split_block_state
from src.minecraft.deployment import local_runs
from src.minecraft.palette_v62 import Assets

NAMES = {"color-only": "V6.2 Color", "semantic-retrieval": "V6.2 Semantic", "full": "V6.2 Full"}
ANGLES = ("front", "back", "left", "right", "top", "isometric", "opposite_isometric")


def textured_front(data, preview, output, assets, palette):
    info = load_json(preview.with_suffix(".projection.json"))
    with np.load(preview.with_suffix(".pixels.npz"), allow_pickle=False) as archive:
        mapping = archive["block_index"]
    lut = np.full(np.prod(data.dimensions)+1, -1, dtype=np.int32)
    lut[1+np.ravel_multi_index(data.coordinates.T, data.dimensions)] = data.palette_indices
    indices = lut[mapping]
    with Image.open(preview) as image:
        rgb = np.array(image)
    scale = info["scale"]
    origin_x, origin_y = info["pixel_origin"]
    for i, state in enumerate(data.palette):
        name = split_block_state(state)[0]
        if name not in palette or "north" not in palette[name]["faces"]:
            continue
        y, x = np.where(indices == i)
        tile, _ = assets.texture(palette[name]["faces"]["north"])
        texture = np.asarray(tile)
        u = (((x+.5-origin_x)/scale+.5) % 1 * tile.width).astype(int)
        v = (((y+.5-origin_y)/scale+.5) % 1 * tile.height).astype(int)
        visible = texture[v, u, 3] > 0
        rgb[y[visible], x[visible]] = (texture[v[visible], u[visible], :3]*.66).astype(np.uint8)
    Image.fromarray(rgb).save(output)
    return output


def graphs(report, metrics, tables, palette, mani):
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    roles = tuple(next(iter(metrics.values()))["components"])
    x = np.arange(len(roles), dtype=float)
    for i,(name, result) in enumerate(metrics.items()):
        ax.bar(x + (i-1.5)*.2, [result["components"][role]["delta_e_00"] for role in roles], .2, label=name)
    ax.set_xticks(x, [name.replace("_", " ") for name in roles], rotation=20)
    ax.set_ylabel("CIEDE2000, lower is closer")
    ax.legend()
    fig.savefig(report/"component_color_error.png", dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (group, table) in zip(axes, tables.items(), strict=True):
        for family in sorted({row["family"] for row in table["all"].values() if row["eligible"]}):
            items = [row for row in table["all"].values() if row["eligible"] and row["family"] == family]
            ax.scatter([row["color_score"] for row in items], [row["texture_std_difference"] for row in items], label=family, s=16, alpha=.7)
        ax.set(title=group.title(), xlabel="Equal-component CIEDE2000", ylabel="Absolute texture contrast difference (L*)")
    axes[0].legend(fontsize=7)
    fig.savefig(report/"material_suitability_tradeoff.png", dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    categories = ["registered", "resolved", "eligible", "excluded"]
    axes[0].barh(categories, [mani[k] for k in categories], color=["#506d8e", "#718e9e", "#6c9e86", "#998575"])
    for j,k in enumerate(categories):
        axes[0].text(mani[k], j, f" {mani[k]}", va="center")
    colors = [face_appearance(item, {"up": .5, "north": .5}) for item in palette.values() if item["eligible"]]
    axes[1].scatter([row["lab"][1] for row in colors], [row["lab"][2] for row in colors],
                    c=np.asarray([row["rgb"] for row in colors])/255, edgecolors="#262f3a", linewidth=.25, s=45)
    axes[1].set(xlabel="CIELAB a*", ylabel="CIELAB b*", title="Eligible material colors")
    fig.savefig(report/"tiles/palette-distribution.png", dpi=150)
    plt.close(fig)


def details(report, source, new, view):
    records = []
    for role, camera in (("main_roof", "top"), ("raised_roof", "isometric"), ("main_wall", "front"),
                         ("raised_wall", "right"), ("foundation", "back")):
        before = view("V6.1 Full", source.data, camera)
        after = view("V6.2 Full", new, camera)
        with np.load(before.with_suffix(".pixels.npz"), allow_pickle=False) as file:
            mapping = file["block_index"]
        code = np.flatnonzero(source.masks[role])+1
        y, x = np.where(np.isin(mapping, code))
        area = (max(0, int(x.min())-15), max(0, int(y.min())-15),
                min(mapping.shape[1], int(x.max())+16), min(mapping.shape[0], int(y.max())+16))
        for name, path in (("V6.1", before), ("V6.2", after)):
            output = report/"tiles"/f"{role}-{name}-detail.png"
            with Image.open(path) as image:
                image.crop(area).save(output)
            records.append((f"{role.replace('_',' ')} | {name}", output))
    montage(records, report/"detailed_surface_comparison.png", 2, 490, 260)


def appearance_card(role, row, tiles):
    card = Image.new("RGB", (320, 160), "#e6ebf2")
    with Image.open(row["crop"]) as photo:
        photo = photo.convert("RGB")
        photo.thumbnail((228, 144))
        card.paste(photo, ((228-photo.width)//2, (160-photo.height)//2))
    card.paste(tuple(map(round, row["trimmed_median_rgb"])), (244, 12, 308, 148))
    target = tiles/f"appearance-{role}.png"
    card.save(target)
    return target


def main():
    report, shared = REPORT, REPORT/"shared"
    opts = read_yaml(CONFIG)
    source = loaded()
    tiles = report/"tiles"
    tiles.mkdir(exist_ok=True)
    runs = {label: Path(path) for label,path in load_json(report/"run_index.json").items()}
    good = {NAMES[key]: path for key,path in runs.items()}
    full = runs["full"]
    mani = load_json(shared/"source_palette_manifest.json")
    palette = load_json(shared/"resolved_palette_metadata.json")
    refs = load_json(shared/"reference_appearance.json")["components"]
    tables = load_json(shared/"candidate_rankings.json")
    plan = load_json(shared/"material_selection_response.json")["response"]
    choices = {row["group"]: row for row in plan["selections"]}
    metrics = {"V6.1 Full": load_json(report/"historical_evaluation.json"),
               **{key: load_json(path/"material_evaluation.json") for key,path in good.items()}}
    versions = {"V6.1 Full": source.data, **{key: BlockData.load_npz(path/"block_data.npz") for key,path in good.items()}}
    swatches = {values["block"] for data in metrics.values() for values in data["components"].values()}
    colors = {key: face_appearance(row, opts["faces"]["roof"])["rgb"] for key,row in palette.items()}
    def view(name, data, angle):
        path = tiles/f"{name}-{angle}.png"
        if not path.exists():
            render_view(data, angle, path, colors, direction=CAMERAS[angle])
        return path
    graphs(report, metrics, tables, palette, mani)
    montage([("Official registry and eligible Lab palette", tiles/"palette-distribution.png"),
             *[(block, swatch(shared, block)) for block in sorted(swatches)]],
            report/"minecraft_palette_overview.png", 3, 525, 310)
    appearance_cards = {role: appearance_card(role, row, tiles) for role,row in refs.items()}
    montage([("Publisher | unknown camera pose", source.reference),
             *[(f"{role} | RGB {row['trimmed_median_rgb']} | Lab {tuple(round(v,1) for v in row['lab'])}", appearance_cards[role])
               for role,row in refs.items()]], report/"reference_component_appearance.png", 3, 460, 300)
    for group in ("roof", "wall"):
        cards = [(role + " | trimmed median swatch", appearance_cards[role]) for role in opts["groups"][group]]
        cards += [(label(row) + (" | Luna" if choices[group]["block"] == row["block"] else "") +
                   (" | V6.1" if row["block"] == source.historical[opts["groups"][group][0]] else ""), swatch(shared, row["block"]))
                  for row in tables[group]["shortlist"]]
        montage(cards, report/f"{group}_top_k_candidates.png", 3, 460, 170)
    cards = []
    for label_name, rows in metrics.items():
        reasons = {"V6.1 Full": ["Archived registry", "Roof selected within the four editable V6.1 candidates."],
                   "V6.2 Color": ["Numerical optimum", "Ranks eligible blocks by shared-group CIEDE2000."],
                   "V6.2 Semantic": ["Deterministic retrieval", "Adds family preference and texture contrast."],
                   "V6.2 Full": ["Luna with texture evidence", "Kept brick courses and stone, chose cooler clay."]}
        title, description = reasons[label_name]
        card = text_card(tiles/f"material-reason-{label_name}.png", title, [description])
        cards.append((label_name, card))
        for group, roles in opts["groups"].items():
            name = rows["components"][roles[0]]["block"]
            table = tables[group]["all"][name]
            cards.append((f"{label_name} | {group} | {label(table)}", swatch(shared, name)))
    montage(cards, report/"material_retrieval_comparison.png", 4, 425, 155)
    details(report, source, versions["V6.2 Full"], view)
    v4 = load_json(Path("outputs/reports/agent-v4/focused/run_index.json"))["runs"]
    v5 = load_json(Path("outputs/reports/agent-v5/run_index.json"))
    astra = load_json(Path("outputs/reports/m16-astra/run_index.json"))
    v6 = load_json(Path("outputs/reports/agent-v6/run_index.json"))
    base_path = Path(source.input_manifest["baseline"])
    prior = {"Baseline": base_path, "V3": Path(v4["V3 geometry"])/"block_data.npz",
             "Luna V5": Path(v5["V5 boxes"])/"final/block_data.npz",
             "Astra V5": Path(astra["Astra Boxes"])/"final/block_data.npz",
             "V6 Boxes": Path(v6["V6 Boxes"])/"block_data.npz"}
    scenes = {**{key: BlockData.load_npz(path) for key,path in prior.items()}, **versions}
    blank = text_card(tiles/"no-publisher-view.png", "Publisher image unregistered", ["A matched camera view is unavailable."])
    combined = []
    for camera in ANGLES:
        combined.extend([("Publisher | actual pose", source.reference if camera == "isometric" else blank),
                         *[(f"{key} | {camera}", view(key, data, camera)) for key,data in scenes.items()]])
    montage(combined, report/"final_comparison.png", 10, 340, 270)
    chosen = load_json(full/"canonical_material_registry.json")["groups"]
    montage([("V6.1 | historical material", view("V6.1 Full", source.data, "isometric")),
             ("V6.2 | Luna and expanded palette", view("V6.2 Full", versions["V6.2 Full"], "isometric")),
             *[(f"{group} | {block}", swatch(shared, block)) for group,block in chosen.items()]],
            report/"final_material_preview.png", 2, 660, 425)
    with ZipFile(mani["client_jar"]) as archive:
        assets = Assets(archive)
        fronts = [(name + " | vanilla north face | offline", textured_front(data, view(name, data, "front"),
                   tiles/f"{name}-textured.png", assets, palette)) for name,data in versions.items()]
    montage(fronts, report/"final_texture_preview.png", 2, 530, 350)
    deployment = local_runs({"scene": "demo-building", "resolution": 64,
                             "conditions": {name: ("agent-v6-2", key) for key,name in NAMES.items()}})
    write_json(report/"deployment_index.json", deployment)
    write_json(report/"comparison_metrics.json", metrics)
    write_json(report/"palette_family_counts.json", dict(Counter(row["family"] for row in palette.values() if row["eligible"])))


if __name__ == "__main__":
    main()

"""Measure a publisher image and retrieve repeatable grouped material shortlists."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.color import deltaE_ciede2000, rgb2lab

from src.agents.roof_materials_v61 import PHOTO_REGIONS
from src.experiments.artifacts import sha256_file, write_json

# Reviewed positions on the pinned publisher RGB preview. These do not identify any 3D cells.
REGIONS = {
    "main_wall": [[(249, 464), (432, 479), (432, 493), (251, 479)],
                  [(349, 533), (370, 535), (370, 553), (349, 550)]],
    "raised_wall": [[(114, 372), (128, 374), (130, 503), (116, 514)],
                    [(175, 374), (195, 373), (195, 393), (175, 392)]],
    **{key: [points] for key, points in PHOTO_REGIONS.items()},
    "foundation": [[(186, 538), (425, 565), (425, 573), (185, 544)]],
}

DESCRIPTIONS = {
    "main_wall": "Warm reddish-orange masonry with repeated brick and mortar variation.",
    "raised_wall": "Reddish masonry with visible mortar, weathering, and changing exposure.",
    "main_roof": "Pale blue-gray panels with narrow parallel seams.",
    "raised_roof": "Cooler exposed facets and darker blue-gray panels with narrow seams.",
    "foundation": "Thin pale gray perimeter strip, subject to ground and mortar mixing.",
}


def sample(image, polygons):
    mask = Image.new("1", image.size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        draw.polygon([(round(x*image.width/750), round(y*image.height/750)) for x,y in polygon], fill=1)
    valid = np.asarray(mask)
    pixels = np.asarray(image)
    values = pixels[valid]
    lo, hi = np.quantile(values.mean(1), [.15, .85])
    keep = valid & (pixels.mean(2) >= lo) & (pixels.mean(2) <= hi)
    trimmed = pixels[keep]
    colors = rgb2lab(trimmed.astype(float)/255)
    luma = rgb2lab(pixels.astype(float)/255)[..., 0]
    neighbor_x = keep[:, 1:] & keep[:, :-1]
    neighbor_y = keep[1:] & keep[:-1]
    horizontal = np.abs(np.diff(luma, axis=1))[neighbor_x]
    vertical = np.abs(np.diff(luma, axis=0))[neighbor_y]
    edges = np.r_[horizontal, vertical]
    bins, ids, counts = np.unique(np.floor(colors/[8, 5, 5]).astype(int), axis=0, return_inverse=True, return_counts=True)
    dominant = [{"lab": colors[ids == index].mean(0).tolist(), "fraction": int(counts[index])/len(colors),
                 "lab_bin": bins[index].tolist()} for index in sorted(range(len(bins)), key=lambda i: (-counts[i], i))[:5]]
    median = np.median(trimmed, axis=0)
    result = {"pixels": int(valid.sum()), "trimmed_pixels": int(keep.sum()), "median_rgb": np.median(values, axis=0).tolist(),
              "trimmed_median_rgb": median.tolist(), "mean_rgb": values.mean(0).tolist(),
              "lab": rgb2lab(median/255).tolist(), "color_variance_rgb": trimmed.var(0).tolist(),
              "lightness_p10_p50_p90": np.quantile(colors[:, 0], [.1, .5, .9]).tolist(),
              "chroma_p10_p50_p90": np.quantile(np.linalg.norm(colors[:,1:], axis=1), [.1,.5,.9]).tolist(),
              "dominant_lab_bins": dominant, "luma_std": float(colors[:,0].std()),
              "edge_strength": float(edges.mean()) if len(edges) else 0.0}
    return result, mask, keep


def reference(reference_path, folder, regions=None, descriptions=None):
    rows, masks = {}, {}
    with Image.open(reference_path) as original:
        image = original.convert("RGB")
    for role, polygons in (REGIONS if regions is None else regions).items():
        stats, mask, keep = sample(image, polygons)
        canvas = Image.new("RGB", image.size, "#e2e8f0")
        canvas.paste(image, mask=mask)
        target = folder/f"{role}_photo.png"
        canvas.crop(mask.getbbox()).save(target)
        masks[role] = np.asarray(mask)
        masks[f"{role}_trimmed"] = keep
        rows[role] = {**stats, "crop": str(target), "polygon_750px": polygons,
                      "texture_description": (DESCRIPTIONS if descriptions is None else descriptions)[role],
                      "crop_confidence": "limited" if role == "foundation" else "reviewed_visible_surface",
                      "provenance": "publisher image, reviewed 2D sample, unregistered camera"}
    write_json(folder/"reference_appearance.json", {"reference_sha256": sha256_file(reference_path), "components": rows})
    np.savez_compressed(folder/"reference_sampling_masks.npz", **masks)
    return rows


def face_appearance(row, weights):
    stats = row["face_stats"]
    shared = {face: weight for face, weight in weights.items() if face in stats}
    if not shared:
        shared = dict.fromkeys(stats, 1.0)
    total = sum(shared.values())
    weighted = {}
    for field in ("rgb", "lab", "luma_std", "edge_strength"):
        terms = [np.asarray(stats[face][field]) * weight/total for face, weight in shared.items()]
        weighted[field] = np.asarray(sum(terms)).tolist()
    return weighted


def scores(appearance, refs, roles):
    target = np.asarray([refs[key]["lab"] for key in roles])
    distances = deltaE_ciede2000(target, np.broadcast_to(appearance["lab"], target.shape))
    return {"components": dict(zip(roles, map(float, distances), strict=True)),
            "delta_e_76": dict(zip(roles, np.linalg.norm(target-appearance["lab"], axis=1).tolist(), strict=True)),
            "color_score": float(distances.mean()), "worst": float(distances.max()),
            "sample_weighted": float(np.average(distances, weights=[refs[role]["trimmed_pixels"] for role in roles]))}


def retrieve(palette, refs, group, roles, opts, historical):
    rows = []
    for block, item in palette.items():
        appearance = face_appearance(item, opts["faces"][group])
        score = scores(appearance, refs, roles)
        family = item["family"]
        penalty = opts["compatibility"][group].get(family)
        contrast = float(np.mean([abs(refs[role]["luma_std"]-appearance["luma_std"]) for role in roles]))
        texture_penalty = min(3, contrast/6)
        rows.append({"block": block, "family": family, "eligible": item["eligible"], "appearance": appearance, **score,
                     "texture_std_difference": contrast, "texture_penalty": texture_penalty, "family_penalty": penalty,
                     "semantic_score": score["color_score"] + penalty + texture_penalty if penalty is not None else None,
                     "exclusions": item["reasons"]})
    eligible = [row for row in rows if row["eligible"]]
    color = sorted(eligible, key=lambda row: (row["color_score"], row["block"]))
    semantic = sorted(eligible, key=lambda row: (row["semantic_score"], row["block"]))
    diversity = {}
    for item in semantic:
        diversity.setdefault(item["family"], item)
    # Keep the optima as well as the best representatives of plausible families and the historical control.
    previous = [row for row in eligible if row["block"] == historical]
    merged = {}
    ordered = [*color[:3], *semantic[:3], *previous, *diversity.values(), *semantic]
    for item in ordered:
        merged.setdefault(item["block"], item)
        if len(merged) >= opts["top_k"]:
            break
    return {"color_best": color[0]["block"], "semantic_best": semantic[0]["block"],
            "color_rank": [row["block"] for row in color], "semantic_rank": [row["block"] for row in semantic],
            "shortlist": list(merged.values()), "all": {row["block"]: row for row in rows},
            "closest_excluded": sorted((row for row in rows if not row["eligible"]),
                                       key=lambda row: (row["color_score"], row["block"]))[:10]}


def rankings(palette, refs, opts, historical, folder):
    result = {group: retrieve(palette, refs, opts.get("group_families", {}).get(group, group), roles, opts, historical[roles[0]])
              for group, roles in opts["groups"].items()}
    write_json(folder/"candidate_rankings.json", result)
    with (folder/"color_distance_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "block", "eligible", "component", "delta_e_00", "delta_e_76", "family"))
        for group, table in result.items():
            for row in table["all"].values():
                for role, distance in row["components"].items():
                    writer.writerow((group, row["block"], row["eligible"], role, distance, row["delta_e_76"][role], row["family"]))
    return result


def swatch_assets(assets, palette, blocks, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for block in sorted(set(blocks)):
        paths = palette[block]["faces"]
        rgb = Image.new("RGB", (128, 64), "#e2e8f0")
        for i, label in enumerate(("up", "north")):
            image, _ = assets.texture(paths[label])
            rgb.paste(image.resize((64, 64), Image.Resampling.NEAREST).convert("RGB"), (64*i, 0))
        rgb.save(destination/f"{block.split(':', 1)[1]}.png")


def swatch(folder, block):
    return Path(folder)/"swatches"/f"{block.split(':', 1)[1]}.png"

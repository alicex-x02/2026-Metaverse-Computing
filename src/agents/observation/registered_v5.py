"""State-bound clean registered observations and exact crop transforms."""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from src.agents.grounding.semantic_v4 import RegisteredView, surface
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.geometry.editing_preview import VIEWS, render_view

CAMERAS = {**VIEWS, "opposite_isometric": (1, .85, 1), "raised_roof": (1, 1.8, -1)}


@dataclass(frozen=True)
class CropMap:
    parent_size: tuple[int, int]
    bounds: tuple[int, int, int, int]
    zoom: int = 1
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def size(self):
        x0, y0, x1, y1 = self.bounds
        l, t, r, b = self.padding
        return (x1 - x0) * self.zoom + l + r, (y1 - y0) * self.zoom + t + b

    def __post_init__(self):
        x0, y0, x1, y1 = self.bounds
        w, h = self.parent_size
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and self.zoom > 0 and min(self.padding) >= 0):
            raise ValueError("Invalid crop, zoom, or letterbox.")

    def parent_from_normalized(self, point):
        x, y = point
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Outside normalized input.")
        w, h = self.size
        x, y = min(w - 1, int(x * w)), min(h - 1, int(y * h))
        l, t, r, b = self.padding
        if not (l <= x < w-r and t <= y < h-b):
            raise ValueError("Point is in the letterbox.")
        return (self.bounds[0] + (x-l)//self.zoom, self.bounds[1] + (y-t)//self.zoom)

    def normalized_from_parent(self, point):
        x, y = point
        x0, y0, x1, y1 = self.bounds
        if not (x0 <= x < x1 and y0 <= y < y1):
            raise ValueError("Point outside crop.")
        w, h = self.size
        l, t, _, _ = self.padding
        return ((l+(x-x0+.5)*self.zoom)/w, (t+(y-y0+.5)*self.zoom)/h)

    def apply(self, image):
        x0, y0, x1, y1 = self.bounds
        output = np.repeat(np.repeat(image[y0:y1, x0:x1], self.zoom, axis=0), self.zoom, axis=1)
        l, t, r, b = self.padding
        return np.pad(output, [(t, b), (l, r)] + [(0, 0)] * (output.ndim - 2))

    def prompt(self, loc):
        w, h = self.size
        def pixel(point):
            self.parent_from_normalized(point)
            return [min(size - 1, int(v * size)) for v, size in zip(point, self.size, strict=True)]
        a, b = pixel(loc.box[:2]), pixel(loc.box[2:])
        pos = pixel(loc.positive)
        if not all(lo < p < hi for lo, p, hi in zip(a, pos, b, strict=True)) or b[0]-a[0] < 4 or b[1]-a[1] < 4:
            raise ValueError("Box or positive click collapses at the model image resolution.")
        negatives = [pixel(n) + [0] for n in loc.negative]
        if any(row[:2] == pos for row in negatives):
            raise ValueError("Positive and negative clicks collapse to one pixel.")
        return {"box": a+b, "points": [pos + [1], *negatives], "model_size": [w, h]}


class Observer:
    def __init__(self, folder, data, palette, state_hash):
        self.folder, self.data, self.palette, self.state_hash = folder, data, palette, state_hash
        self.occupied = set(map(tuple, data.coordinates.tolist()))
        self.parents = folder / "registered_parents"
        self.parents.mkdir()
        self.observations = folder / "observations"
        for part in ("renders", "cameras"):
            (self.observations / part).mkdir(parents=True)
        self.manifest = {"initial_block_data_sha256": state_hash, "views": {}}

    def parent(self, name):
        path = self.parents / f"{name}.png"
        if not path.is_file():
            render_view(self.data, name, path, self.palette, direction=CAMERAS[name])
        camera = load_json(path.with_suffix(".projection.json"))
        with np.load(path.with_suffix(".pixels.npz"), allow_pickle=False) as mapping:
            pixels = mapping["block_index"]
        return path, RegisteredView(pixels, camera)

    def inventory(self, names, target):
        result = {}
        for name in names:
            _, view = self.parent(name)
            visible = view.lift(view.pixels > 0)
            result[name] = {"direction": list(CAMERAS[name]), "visible_building": len(visible),
                            "visible_target_proxy": len(target & visible) if target else None}
        return result

    def observe(self, name, key, target, detail):
        path, parent = self.parent(name)
        mask = parent.pixels > 0
        if target:
            codes = np.ravel_multi_index(np.asarray(sorted(target)).T, parent.dimensions) + 1
            target_mask = np.isin(parent.pixels, codes)
            if target_mask.sum() >= 40:
                mask = target_mask
        yy, xx = np.where(mask)
        w, h = parent.pixels.shape[::-1]
        pad = 26 if target else 14
        bounds = (max(0, int(xx.min())-pad), max(0, int(yy.min())-pad),
                  min(w, int(xx.max())+pad+1), min(h, int(yy.max())+pad+1))
        zoom = 2 if detail and max(bounds[2]-bounds[0], bounds[3]-bounds[1]) <= 470 else 1
        transform = CropMap((w, h), bounds, zoom)
        pixels = transform.apply(parent.pixels)
        x0, y0, _, _ = bounds
        camera = {**parent.camera, "image_size": list(transform.size),
                  "scale": parent.camera["scale"] * zoom,
                  "pixel_origin": ((np.asarray(parent.camera["pixel_origin"])-[x0, y0]+.5)*zoom-.5).tolist()}
        top = self.observations
        rgb = top / "renders" / f"{key}.png"
        with Image.open(path) as image:
            Image.fromarray(transform.apply(np.asarray(image.convert("RGB")))).save(rgb)
        out = rgb.with_suffix(".pixels.npz")
        np.savez_compressed(out, block_index=pixels)
        cfg = top / "cameras" / f"{key}.projection.json"
        write_json(cfg, camera)
        self.manifest["views"][key] = {k: str(p.relative_to(top)) for k, p in
                                       {"image": rgb, "camera": cfg, "visible_voxels": out}.items()}
        record = {"observation_id": key, "view": name, "transform": asdict(transform),
                  "state_sha256": self.state_hash, "image_sha256": sha256_file(rgb),
                  "visibility_sha256": sha256_file(out), "camera_sha256": sha256_file(cfg),
                  "parent_image": str(path.relative_to(self.folder)),
                  "crop_strategy": "projected geometry hint" if target else "foreground extent"}
        return rgb, RegisteredView(pixels, camera), transform, record


def check_localization(view, prompt, occupied, role, category):
    x0, y0, x1, y1 = prompt["box"]
    window = view.pixels[y0:y1+1, x0:x1+1]
    foreground = float((window > 0).mean())
    if category in {"door", "window"}:
        if view.camera["camera_direction"][1] or foreground < .05:
            return "opening_requires_visible_facade_context"
        return None
    if foreground < .25:
        return "insufficient_foreground"
    selected = np.zeros_like(view.pixels, bool)
    selected[y0:y1+1, x0:x1+1] = True
    if len(surface(view, selected, occupied, role)) < 6:
        return "incompatible_visible_surface"
    return None

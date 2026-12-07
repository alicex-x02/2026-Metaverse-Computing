"""Orthographic block views with a lossless pixel-to-block lookup."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from src.geometry.mesh_preview import _view
from src.minecraft.block_data import BlockData, split_block_state

VIEWS = {"front": (0, 0, -1), "back": (0, 0, 1), "left": (-1, 0, 0), "right": (1, 0, 0),
         "top": (0, 1, 0), "isometric": (-1, 0.85, -1)}
BACKGROUND = "#f0f3f8"
INK = "#152438"
REGION_COLORS = ("#c45630", "#8560b4", "#2c848a", "#3370a8", "#9a6a35", "#577743",
                 "#b04368", "#556a81", "#b28c35", "#43698a")


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (860, 650), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((26, 20), title, fill=INK, font=ImageFont.load_default(size=26))
    draw.text((26, 55), subtitle, fill=INK, font=ImageFont.load_default(size=14))
    return image, draw


def montage(paths: list[tuple[str, Path]], path: Path, columns: int, width: int, height: int) -> None:
    rows = (len(paths) + columns - 1) // columns
    output = Image.new("RGB", (width * columns, (height + 30) * rows), "#e6ebf2")
    draw = ImageDraw.Draw(output)
    for i, (label, source) in enumerate(paths):
        col, row = i % columns, i // columns
        left, top = width * col, (height + 30) * row
        with Image.open(source) as image:
            ratio = min(width / image.width, height / image.height)
            resized = image.convert("RGB").resize((int(image.width * ratio), int(image.height * ratio)),
                                                 Image.Resampling.LANCZOS)
        output.paste(resized, (left + (width - resized.width) // 2, top + 25))
        draw.text((left + 5, top + 5), label, fill=INK)
    output.save(path)


def render_multiview_sheet(data: BlockData, tag: str, output: Path, palette: dict) -> Path:
    images = []
    for view in VIEWS:
        path = output / f"{tag}_{view}.png"
        if not path.exists():
            render_view(data, view, path, palette)
        images.append((view.title(), path))
    sheet = output / f"{tag}_multiview.png"
    montage(images, sheet, 3, 440, 335)
    return sheet


def render_view(data: BlockData, view: str, path: Path, palette: dict,
                *, masks: dict[str, np.ndarray] | None = None, diff: dict | None = None,
                direction: tuple[float, float, float] | None = None) -> dict:
    direction = direction if direction is not None else VIEWS[view]
    basis = _view(direction)
    extents = np.asarray(data.dimensions, dtype=float)
    corners = np.array(list(np.ndindex(2, 2, 2))) * extents - 0.5
    bounds = corners @ basis
    extent = np.ptp(bounds[:, :2], axis=0)
    scale = min(772 / extent[0], 510 / extent[1])
    center = (bounds[:, :2].max(axis=0) + bounds[:, :2].min(axis=0)) / 2
    origin = np.array([430, 350]) - center * scale * [1, -1]
    image, draw = canvas(f"{view.title()} | Offline blocks",
                         f"Local XYZ 0..{tuple(v - 1 for v in data.dimensions)} | +Y up | camera {direction}")
    mapping = Image.new("I", image.size)
    map_draw = ImageDraw.Draw(mapping)
    coords = data.coordinates
    occupied = np.zeros(tuple(int(x + 2) for x in extents), dtype=bool)
    occupied[tuple((coords + 1).T)] = True
    positions = [tuple(map(int, p)) for p in coords]
    colors = [palette.get(split_block_state(data.palette[int(index)])[0], [154, 164, 183])
              for index in data.palette_indices]
    labels = {}
    if masks:
        for i, (region, mask) in enumerate(masks.items()):
            for pos in mask:
                labels[tuple(map(int, pos))] = (region, ImageColor.getrgb(REGION_COLORS[i % len(REGION_COLORS)]))
    if diff:
        colors = [diff.get(pos, [178, 187, 199]) for pos in positions]
    faces = []
    for axis, value in enumerate(direction):
        if not value:
            continue
        shift = np.zeros(3, dtype=int)
        shift[axis] = 1 if value > 0 else -1
        exposed = np.flatnonzero(~occupied[tuple((coords + 1 + shift).T)])
        quad = np.tile(shift * 0.5, (4, 1))
        horizontal, vertical = [i for i in range(3) if i != axis]
        quad[:, horizontal] = [-0.5, 0.5, 0.5, -0.5]
        quad[:, vertical] = [-0.5, -0.5, 0.5, 0.5]
        for index in exposed:
            projected = (coords[index] + quad) @ basis
            pixels = projected[:, :2] * scale * [1, -1] + origin
            faces.append((projected[:, 2].mean(), int(index), axis, [tuple(p) for p in pixels]))
    for _, index, axis, polygon in sorted(faces, key=lambda item: item[0]):
        rgb = labels.get(positions[index], (None, colors[index]))[1]
        shade = (0.78, 1.0, 0.66)[axis]
        draw.polygon(polygon, fill=tuple(int(c * shade) for c in rgb))
        code = int(np.ravel_multi_index(positions[index], data.dimensions)) + 1
        map_draw.polygon(polygon, fill=code)
    if masks:
        for i, region in enumerate(masks):
            x, y = 26 + (i % 10) * 80, 614 + (i // 10) * 17
            draw.rectangle((x, y, x + 12, y + 12), fill=ImageColor.getrgb(REGION_COLORS[i % len(REGION_COLORS)]))
            draw.text((x + 17, y - 1), region, fill=INK)
    else:
        anchor = np.array([58, 609])
        for axis, vector in zip("XYZ", basis[:, :2], strict=True):
            if np.linalg.norm(vector) > 0.01:
                endpoint = anchor + 27 * vector * [1, -1]
                draw.line((tuple(anchor), tuple(endpoint)), fill=INK, width=2)
                draw.text(tuple(endpoint), f"+{axis}", fill=INK)
    image.save(path)
    np.savez_compressed(path.with_suffix(".pixels.npz"), block_index=np.asarray(mapping, dtype=np.int32))
    info = {"view": view, "basis_xyz": basis.tolist(), "camera_direction": direction, "scale": scale,
            "pixel_origin": origin.tolist(), "screen_signs": [1, -1], "dimensions_xyz": data.dimensions,
            "world_offset": data.offset, "image_size": image.size, "pixel_map": path.with_suffix(".pixels.npz").name,
            "pixel_code": "1 + C-order ravel index of local XYZ; 0 is background"}
    path.with_suffix(".projection.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def render_sections(data: BlockData, path: Path, *, axis: int = 1) -> None:
    name = "xyz"[axis]
    image, draw = canvas("Block sections", f"Local {name.upper()} slices | dark cells are occupied | +Y up")
    occupied = np.zeros(data.dimensions, dtype=np.uint8)
    occupied[tuple(data.coordinates.T)] = 255
    remaining = ["xyz"[i] for i in range(3) if i != axis]
    indices = np.linspace(0, data.dimensions[axis] - 1, 5).astype(int)
    for n, index in enumerate(indices):
        left, top = 26 + 276 * (n % 3), 90 + 260 * (n // 3)
        draw.text((left, top), f"{name.upper()}={index} | {remaining[0].upper()} → {remaining[1].upper()} ↑", fill=INK)
        section = Image.fromarray(255 - occupied.take(index, axis=axis).T[::-1]).convert("RGB")
        section.thumbnail((250, 220), Image.Resampling.NEAREST)
        factor = max(1, min(250 // section.width, 220 // section.height))
        image.paste(section.resize((section.width * factor, section.height * factor), Image.Resampling.NEAREST),
                    (left, top + 25))
    image.save(path)

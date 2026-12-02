"""CPU-only orthographic previews of triangle meshes and exported blocks."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from src.minecraft.block_data import BlockData

VIEWS = (("Oblique", (-1, 0.85, -1)), ("Front (-Z)", (0, 0, -1)),
         ("Side (+X)", (1, 0, 0)), ("Top (+Y)", (0, 1, 0)))


def _view(direction: tuple[float, float, float]) -> np.ndarray:
    toward = np.asarray(direction) / np.linalg.norm(direction)
    up = np.array([0, 0, 1]) if abs(toward[1]) == 1 else np.array([0, 1, 0])
    right = np.cross(up, toward)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(toward, right), toward))


def _draw(ax, polygons: np.ndarray, shades: np.ndarray, direction: tuple, size: float) -> None:
    projected = polygons @ _view(direction)
    depth = np.argsort(projected[:, :, 2].mean(axis=1))
    rgb = shades[:, None] * [0.79, 0.83, 0.88]
    ax.add_collection(PolyCollection(projected[depth, :, :2], facecolors=rgb[depth],
                                     edgecolors="none", antialiased=False))
    midpoint = (projected[:, :, :2].min(axis=(0, 1)) + projected[:, :, :2].max(axis=(0, 1))) / 2
    ax.set(xlim=midpoint[0] + np.array([-size, size]), ylim=midpoint[1] + np.array([-size, size]),
           aspect="equal")
    ax.axis("off")


def _triangle_shades(triangles: np.ndarray) -> np.ndarray:
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    light = np.array([-0.4, 0.85, -0.34])
    return 0.5 + 0.47 * np.abs(normal @ light) / np.maximum(length, 1e-12)


def mesh_preview(original, cropped, target: Path, label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    fig.suptitle(f"{label} | Source mesh and crop", fontsize=16, fontweight="bold")
    for ax, mesh, title, direction in (
        (axes[0], original, "Original · oblique", VIEWS[0][1]),
        (axes[1], cropped, "Cropped · oblique", VIEWS[0][1]),
        (axes[2], cropped, "Cropped · top (+Y)", VIEWS[3][1]),
    ):
        triangles = np.asarray(mesh.triangles)
        _draw(ax, triangles, _triangle_shades(triangles), direction, 0.62 * max(mesh.extents))
        ax.set_title(title, fontsize=11)
    fig.supxlabel("Offline geometry preview • neutral shading • +Y up", fontsize=9)
    fig.savefig(target, dpi=150, facecolor="#f4f6f8")
    plt.close(fig)


def _exposed_faces(volume: BlockData, direction: tuple) -> tuple[np.ndarray, np.ndarray]:
    # Only draw faces on the exported block surface. No voxels are generated here.
    positions = volume.coordinates + 1
    occupied = np.zeros(np.asarray(volume.dimensions) + 2, dtype=bool)
    occupied[tuple(positions.T)] = True
    faces, shades = [], []
    for axis, component in enumerate(direction):
        if not component:
            continue
        step = np.zeros(3, dtype=int)
        step[axis] = 1 if component > 0 else -1
        exposed = positions[~occupied[tuple((positions + step).T)]] - 1
        corners = np.tile(step * 0.5, (4, 1))
        first, second = [value for value in range(3) if value != axis]
        corners[:, first] = [-0.5, 0.5, 0.5, -0.5]
        corners[:, second] = [-0.5, -0.5, 0.5, 0.5]
        faces.append(exposed[:, None, :] + corners)
        shades.append(np.full(len(exposed), (0.77, 1.0, 0.62)[axis]))
    return np.concatenate(faces), np.concatenate(shades)


def voxel_preview(volume: BlockData, target: Path, label: str, resolution: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    fig.suptitle(f"{label} | {resolution}-block target", fontsize=16, fontweight="bold")
    for ax, (title, direction) in zip(axes.flat, VIEWS, strict=True):
        faces, shades = _exposed_faces(volume, direction)
        _draw(ax, faces, shades, direction, 0.61 * max(volume.dimensions))
        ax.set_title(title, fontsize=11)
    dimensions = " × ".join(map(str, volume.dimensions))
    fig.supxlabel(f"{dimensions} blocks • {len(volume.coordinates):,} occupied • offline preview", fontsize=9)
    fig.savefig(target, dpi=150, facecolor="#f4f6f8")
    plt.close(fig)

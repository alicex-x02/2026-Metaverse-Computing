"""Validate one local Gaussian PLY and optionally visualize its raw coordinates."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from plyfile import PlyParseError

from src.geometry.gaussian_loader import GaussianCloud, load_gaussians

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("detroit-observatory", "haines-shoe-house", "gyeongju-tower", "demo-train", "demo-building")
OPTIONAL = {
    "manifest.json": "Exporter/fixture identity and declared PLY encoding unavailable; schema detection is used.",
    "coordinate_system.json": "Confirm raw up-axis manually. Units default to relative scene units.",
    "cameras.json": "No training camera pose reference or pose-based ROI evidence.",
    "training_config.json": "Training settings cannot be reproduced from this bundle.",
    "reconstruction_metrics.json": "No reconstruction quality scores.",
    "source_render_comparison.png": "No reference-vs-render image comparison.",
    "colmap/sparse/0": "No local COLMAP camera/point files for future registration.",
    "splits": "No explicit original train/test split.",
    "renders/train": "No supplied training-view renders.",
    "renders/test": "No supplied test-view renders.",
    "voxel_export": "No server GPU occupancy; auto can use CPU development voxelization.",
}


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--input-dir", type=Path, help="Alternate scene directory, e.g. a synthetic fixture.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gaussian_conversion.yml")


def read_json(path: Path) -> dict:
    if path.stat().st_size > 65_536:
        raise ValueError(f"Metadata is larger than 64 KiB: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def load_input(args: argparse.Namespace) -> tuple[Path, GaussianCloud, dict, dict, dict]:
    directory = (args.input_dir or ROOT / "data/reconstruction/incoming" / args.scene).resolve()
    path = directory / "point_cloud.ply"
    if not path.is_file():
        raise ValueError(f"Missing input PLY. Copy point_cloud.ply to {path}")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest_path, coord_path = directory / "manifest.json", directory / "coordinate_system.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    coordinates = read_json(coord_path) if coord_path.is_file() else {}
    cloud = load_gaussians(path, manifest, **config["input_limits"])
    return path, cloud, config, manifest, coordinates


def input_summary(path: Path, cloud: GaussianCloud, manifest: dict, coordinates: dict) -> dict:
    return {
        **cloud.summary(), "input_ply": str(path), "manifest": manifest, "coordinate_system": coordinates,
        "missing_optional": {name: note for name, note in OPTIONAL.items() if not (path.parent / name).exists()},
    }


def plot_points(path: Path, panels: list[tuple[str, np.ndarray, np.ndarray]], *, shared_scale: bool = False) -> None:
    """Plot three labeled projections, sampling evenly for bounded draw cost."""
    fig, axes = plt.subplots(len(panels), 3, squeeze=False, figsize=(11, 3.1 * len(panels)), layout="constrained")
    bounds = None
    if shared_scale:
        first = panels[0][1]
        bounds = first.min(axis=0), first.max(axis=0)
    try:
        for row, (name, positions, rgb) in enumerate(panels):
            sample = np.linspace(0, len(positions) - 1, min(18_000, len(positions)), dtype=int)
            for column, (x, y) in enumerate(((0, 1), (2, 1), (0, 2))):
                axis = axes[row, column]
                axis.scatter(positions[sample, x], positions[sample, y], c=rgb[sample], s=2, linewidths=0)
                axis.set(title=name, xlabel="XYZ"[x], ylabel="XYZ"[y], aspect="equal")
                if bounds is not None:
                    low, high = bounds
                    pad = np.maximum((high - low) * 0.03, np.ptp([low, high], axis=0).max() * 0.005 + 1e-12)
                    axis.set(xlim=(low[x] - pad[x], high[x] + pad[x]), ylim=(low[y] - pad[y], high[y] + pad[y]))
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=130)
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--preview", type=Path, help="Save a raw XYZ center preview to a new PNG file.")
    args = parser.parse_args()
    try:
        path, cloud, _, manifest, coordinates = load_input(args)
        if args.preview:
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            plot_points(args.preview, [("Raw Gaussian centers", cloud.positions, cloud.rgb)])
        print(json.dumps(input_summary(path, cloud, manifest, coordinates), indent=2, ensure_ascii=False))
    except (OSError, TypeError, ValueError, PlyParseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

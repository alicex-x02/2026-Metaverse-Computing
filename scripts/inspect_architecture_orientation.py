"""Render sampled raw-coordinate projections for manual orientation and ROI review."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from plyfile import PlyData

from src.experiments.artifacts import write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def sample(path):
    data = PlyData.read(path, mmap="r")["vertex"].data
    ids = np.sort(np.random.default_rng(13).choice(len(data), min(165_000, len(data)), replace=False))
    rows = data[ids]
    rows = rows[rows["opacity"] > -2.94443898]
    xyz = np.column_stack([rows[k] for k in ("x", "y", "z")])
    rgb = np.clip(.5 + .28209479177387814 * np.column_stack([rows[f"f_dc_{i}"] for i in range(3)]), 0, 1)
    return xyz, rgb


def review(path, output, clip=3.0):
    points, colors = sample(path)
    quant = np.percentile(points, [0, .3, 1, 5, 50, 95, 99, 99.7, 100], axis=0)
    write_json(output / "raw_axis_quantiles.json", {"xyz_quantiles": quant.tolist(), "sample_count": len(points)})
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    try:
        bounds = np.percentile(points, [clip, 100-clip], axis=0)
        is_core = ((points >= bounds[0]) & (points <= bounds[1])).all(1)
        for index, (x, y, z) in enumerate(((0, 1, 2), (2, 1, 0), (0, 2, 1))):
            for row, sign in enumerate((-1, 1)):
                visible = np.flatnonzero(is_core)
                ordered = visible[np.argsort(points[visible, z] * sign)]
                ax = axs[row, index]
                ax.scatter(points[ordered, x], points[ordered, y], c=colors[ordered], s=.65, linewidths=0)
                ax.set(xlabel="XYZ"[x], ylabel="XYZ"[y], aspect="equal", title=f"Depth {'XYZ'[z]} sign {sign}")
        fig.suptitle("Raw Gaussian centers and SH DC | sampled central quantiles for orientation only")
        fig.savefig(output / f"raw_axes_clip_{clip:g}.png", dpi=96)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ply", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--clip", type=float, default=3.0)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    review(args.ply, args.output, args.clip)

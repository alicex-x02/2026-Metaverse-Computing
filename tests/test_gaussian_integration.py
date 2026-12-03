import json
import struct
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import yaml
from plyfile import PlyData, PlyElement

from scripts.convert_gaussian_to_minecraft import convert
from scripts.inspect_gaussian_input import ROOT
from scripts.run_semantic_editing import NpzGeometry, run
from src.geometry.gaussian_loader import DC_FACTOR, REQUIRED, load_gaussians
from src.geometry.gaussian_preprocessing import (
    UP_ROTATIONS,
    point_selection,
    resolve_orientation,
)
from src.geometry.gaussian_voxelization import (
    CPU_BACKEND,
    GPU_BACKEND,
    PLAYCANVAS_VERSION,
    cpu_voxelize,
    export_on_gpu,
    gpu_voxelize,
    read_playcanvas_octree,
    sha256_file,
)
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.color_mapping import map_to_blocks, palette_colors


def _write_ply(path, points, colors, *, text=False, configure=None):
    rest = [f"f_rest_{i}" for i in range(9)]
    data = np.zeros(len(points), dtype=[(name, "f4") for name in [*sorted(REQUIRED), *rest]])
    for column, axis in enumerate("xyz"):
        data[axis] = points[:, column]
        data[f"f_dc_{column}"] = (colors[:, column] - 0.5) / DC_FACTOR
        data[f"scale_{column}"] = np.log([0.02, 0.04, 0.06][column])
    data["rot_0"] = 2
    data["opacity"] = np.log(3)
    data["f_rest_8"] = 0.25
    if configure:
        configure(data)
    PlyData([PlyElement.describe(data, "vertex")], text=text).write(path)


def write_demo_fixture(directory: Path) -> None:
    """Create an explicitly synthetic house-shaped Gaussian cloud with separate background points."""
    directory.mkdir(parents=True, exist_ok=False)
    x, y, z = np.indices((65, 35, 41)).reshape(3, -1)
    roof_height = 24 + np.minimum(z, 40 - z) // 2
    base = y <= 2
    walls = ((x == 0) | (x == 64) | (z == 0) | (z == 40)) & (y < roof_height)
    door = (z == 0) & (28 <= x) & (x <= 35) & (y < 15)
    windows = (z == 0) & (((10 <= x) & (x <= 19)) | ((45 <= x) & (x <= 54))) & (11 <= y) & (y <= 19)
    roof = y == roof_height
    keep = base | (walls & ~door) | roof
    positions = np.column_stack((x[keep], y[keep], z[keep])) / 8
    colors = np.tile([0.65, 0.36, 0.26], (len(positions), 1))
    colors[base[keep]] = [0.46, 0.46, 0.45]
    colors[windows[keep]] = [0.71, 0.83, 0.87]
    colors[roof[keep]] = [0.42, 0.46, 0.50]
    background = np.array([[-3, 0, -2], [12, 0, 8], [11, 5, -2]])
    _write_ply(directory / "point_cloud.ply", np.concatenate([positions, background]),
               np.concatenate([colors, np.full((len(background), 3), 0.45)]))
    (directory / "manifest.json").write_text('{"ply_format":"graphdeco","synthetic":true}', encoding="utf-8")
    (directory / "coordinate_system.json").write_text('{"up_axis":"+Y"}', encoding="utf-8")


@pytest.fixture
def cloud_path(tmp_path):
    path = tmp_path / "point_cloud.ply"
    points = np.array([[1.5, 1.5, 0.5], [1.6, 1.6, 0.6], [2, 2, 1], [80, 0, 0]])
    colors = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]])
    _write_ply(path, points, colors)
    return path


def test_ply_schema_encoding_covariance_and_memory(cloud_path):
    digest = sha256_file(cloud_path)
    cloud = load_gaussians(cloud_path, {"ply_format": "fastgs"})
    np.testing.assert_allclose(cloud.rgb[0], [1, 0, 0], atol=1e-7)
    np.testing.assert_allclose(cloud.alpha, 0.75)
    np.testing.assert_allclose(cloud.quaternion_wxyz[0], [1, 0, 0, 0])
    np.testing.assert_allclose(cloud.scales[0], [0.02, 0.04, 0.06], rtol=1e-6)
    np.testing.assert_allclose(cloud.covariance(slice(0, 1))[0], np.diag(np.square(cloud.scales[0])))
    assert cloud.sh_rest[0, 8] == 0.25
    assert sha256_file(cloud_path) == digest
    with pytest.raises(ValueError, match="memory"):
        load_gaussians(cloud_path, max_working_bytes=16)
    with pytest.raises(ValueError, match="quaternion_order"):
        load_gaussians(cloud_path, {"quaternion_order": "xyzw"})


def test_ascii_rotation_and_invalid_values(tmp_path):
    path = tmp_path / "points.ply"
    points, colors = np.zeros((1, 3)), np.ones((1, 3))

    def rotate(data):
        data["rot_3"] = data["rot_0"]

    _write_ply(path, points, colors, text=True, configure=rotate)
    cloud = load_gaussians(path)
    np.testing.assert_allclose(np.diag(cloud.covariance(slice(None))[0]),
                               np.square(cloud.scales[0, [1, 0, 2]]))

    def invalidate(data):
        data["opacity"] = np.nan

    _write_ply(path, points, colors, configure=invalidate)
    with pytest.raises(ValueError, match="opacity"):
        load_gaussians(path)


@pytest.mark.parametrize(("elements", "message"), [
    ({"vertex": "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                "property uchar green\nproperty uchar blue"}, "RGB point cloud"),
    ({"vertex": "property float x", "face": "property list uchar int vertex_indices"}, "mesh PLY"),
    ({"vertex": "property uint packed_position"}, "compressed Gaussian"),
    ({"vertex": "property float opacity"}, "incomplete or unsupported Gaussian"),
])
def test_reject_other_ply_kinds(tmp_path, elements, message):
    source = tmp_path / "input.ply"
    header = "".join(f"element {key} 1\n{description}\n" for key, description in elements.items())
    source.write_text(f"ply\nformat ascii 1.0\n{header}end_header\n", encoding="ascii")
    with pytest.raises(ValueError, match=message):
        load_gaussians(source)


def test_crop_transform_cpu_and_correspondence(cloud_path):
    cloud = load_gaussians(cloud_path)
    indices, counts = point_selection(cloud, {"roi": [[0, 0, 0], [3, 3, 3]], "max_scale": 1})
    assert counts["selected"] == 3
    with pytest.raises(ValueError, match="Up-axis is unverified"):
        resolve_orientation(None, {}, {})
    result = cpu_voxelize(cloud, indices, up_axis="+Z", units="relative scene units", resolution=32,
                          offset=(1, 2, 3), max_voxels=1024, correspondence=True)
    assert result.backend == CPU_BACKEND and max(result.dims) == 32
    forward = result.transform.forward(cloud.positions[indices])
    np.testing.assert_allclose(result.transform.inverse(forward), cloud.positions[indices])
    np.testing.assert_allclose(np.c_[cloud.positions[indices], np.ones(len(indices))]
                               @ result.transform.matrix.T, np.c_[forward, np.ones(len(indices))])
    for axis, rotation in UP_ROTATIONS.items():
        direction = np.eye(3)["XYZ".index(axis[1])] * (+1 if axis[0] == "+" else -1)
        np.testing.assert_array_equal(np.asarray(rotation) @ direction, [0, 1, 0])
        assert np.linalg.det(rotation) == 1
    np.testing.assert_array_equal(result.correspondence[0], indices)
    np.testing.assert_allclose(result.rgb[result.correspondence[1][0]], cloud.rgb[0])


def _octree(directory):
    header = directory / "scene.voxel.json"
    header.write_text(json.dumps({
        "version": "1.1", "leafSize": 4, "treeDepth": 1, "nodeCount": 3, "leafDataCount": 2,
        "numInteriorNodes": 1, "numMixedLeaves": 1,
        "voxelResolution": 1, "gridBounds": {"min": [-5, -5, 0], "max": [3, 3, 8]},
    }), encoding="utf-8")
    # Root children at octants 0 and 7. Octant 0 has voxel 15 only; octant 7 is solid.
    header.with_suffix(".bin").write_bytes(struct.pack("<5I", 0x81000001, 0, 0xFF000000, 1 << 15, 0))
    return header


def test_playcanvas_octree_import_and_color_fallback(cloud_path, tmp_path):
    path = _octree(tmp_path)
    coords, origin, pitch = read_playcanvas_octree(path, 1000)
    assert len(coords) == 65 and pitch == 1
    assert [3, 3, 0] in coords.tolist()
    np.testing.assert_array_equal(origin, [-5, -5, 0])
    with pytest.raises(ValueError, match="exceeds max_voxels"):
        read_playcanvas_octree(path, 5)
    digest = sha256_file(cloud_path)
    sidecar = {
        "tool": "playcanvas-splat-transform", "tool_version": PLAYCANVAS_VERSION,
        "raw_ply_sha256": digest, "resolution": 32, "source_frame": "untransformed-graphdeco-ply",
        "sha256": {file.name: sha256_file(file) for file in (path, path.with_suffix(".bin"))},
    }
    (tmp_path / "export.json").write_text(json.dumps(sidecar), encoding="utf-8")
    cloud = load_gaussians(cloud_path)
    kwargs = {"directory": tmp_path, "source_sha256": digest, "up_axis": "+Y", "units": "relative scene units",
              "resolution": 32, "offset": (0, 0, 0), "max_voxels": 1000, "roi": None, "correspondence": True}
    result = gpu_voxelize(cloud, np.arange(3), **kwargs)
    assert result.backend == GPU_BACKEND
    assert (result.support > 0).sum() == 1 and result.support.max() == 2
    match = result.correspondence[1][0]
    np.testing.assert_allclose(result.transform.inverse(result.coordinates[match] + 0.5), [1.5, 1.5, 0.5])
    colors = {"minecraft:red_wool": [128, 0, 128], "minecraft:stone": [128, 128, 128]}
    blocks = map_to_blocks(result, colors, "minecraft:stone")
    assert blocks.material_distribution() == {"minecraft:red_wool": 1, "minecraft:stone": 64}
    path.with_suffix(".bin").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checksum"):
        gpu_voxelize(cloud, np.arange(3), **kwargs)


def test_gpu_wrapper_contract_with_mock_command(cloud_path, monkeypatch):
    calls = []

    def fake(command, **_):
        calls.append(command)
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, "", f"splat-transform v{PLAYCANVAS_VERSION} (6a750f9)")
        _octree(Path(command[-1]).parent)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    output = cloud_path.parent / "voxel_export" / "resolution_32"
    export_on_gpu("splat-transform", cloud_path, output, 32, 1.0)
    assert calls[1][1:5] == ["--gpu", "0", "--voxel-size", "1.0"]
    assert json.loads((output / "export.json").read_text())["raw_ply_sha256"] == sha256_file(cloud_path)


def test_objtoschematic_palette_is_reused(tmp_path):
    atlas = tmp_path / "vanilla.atlas"
    atlas.write_text(json.dumps({"formatVersion": 3, "blocks": [
        {"name": "minecraft:stone", "colour": {"r": 0.0, "g": 0.5, "b": 1.0}},
    ]}), encoding="utf-8")
    allowed = {"minecraft:stone": {"rgb": [100, 100, 100]}, "minecraft:bricks": {"rgb": [120, 20, 20]}}
    colors, info = palette_colors(allowed, "auto", atlas)
    assert colors == {"minecraft:stone": [0, 128, 255], "minecraft:bricks": [120, 20, 20]}
    assert info["atlas_entries"] == ["minecraft:stone"]


def test_conversion_schematic_to_existing_agent(tmp_path):
    source = tmp_path / "synthetic"
    write_demo_fixture(source)
    result = tmp_path / "result"
    result.mkdir()
    args = Namespace(scene="detroit-observatory", input_dir=source, config=ROOT / "configs/gaussian_conversion.yml",
                     resolution=32, backend="auto", up_axis=None, roi=[0, 0, 0, 8, 5, 5], correspondence=True)
    report = convert(args, result)
    assert report["backend"] == CPU_BACKEND
    assert report["backend_selection_note"].startswith("No GPU export")
    data = BlockData.load_npz(result / "block_data.npz")
    assert data.to_mock_world().blocks == read_schematic(result / "building.schem").to_mock_world().blocks
    assert NpzGeometry(result).provenance()["input_kind"] == "synthetic"
    assert NpzGeometry(tmp_path).provenance()["source"].startswith("OBJ-derived")
    assert (result / "multiview_preview.png").stat().st_size > 0
    config = yaml.safe_load((ROOT / "configs/semantic_editing.yml").read_text(encoding="utf-8"))
    config["source_dir"] = str(result)
    config["features"]["original_image_input"] = False
    agent = tmp_path / "agent"
    run(config, agent, stage="observation")
    assert json.loads((agent / "observation.json").read_text())["provenance"]["backend"] == CPU_BACKEND

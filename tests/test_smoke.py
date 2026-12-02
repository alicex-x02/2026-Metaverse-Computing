import importlib
import sys

import nbtlib
import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from src.minecraft.mock_world import MockWorld, write_sample_schematic


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize(
    "module",
    (
        "numpy", "scipy", "pandas", "PIL.Image", "plyfile", "trimesh",
        "matplotlib", "dotenv", "pydantic", "requests", "openai", "gdpc",
        "mcschematic", "fastapi", "uvicorn", "pytest", "ruff", "yaml",
    ),
)
def test_required_imports(module):
    importlib.import_module(module)


def test_ply_round_trip(tmp_path):
    points = np.array([(1, 2, 3), (-2, 4, 0)], dtype=[(axis, "f4") for axis in "xyz"])
    path = tmp_path / "sample.ply"
    PlyData([PlyElement.describe(points, "vertex")]).write(path)
    vertices = PlyData.read(path)["vertex"].data
    np.testing.assert_array_equal(vertices, points)


def test_coordinate_transform():
    points = np.array([[1, 2, 3], [-2, 4, 0]])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([10, 0, -2])
    np.testing.assert_array_equal(points @ rotation.T + translation, [[8, 1, 1], [6, -2, -2]])


def test_mock_world():
    world = MockWorld()
    position = (-2, 64, 4)
    assert world.get_block(position) == "minecraft:air"
    world.set_block(position, "minecraft:stone")
    assert world.get_block(position) == "minecraft:stone"
    world.set_block(position, "minecraft:oak_planks")
    assert world.blocks == {position: "minecraft:oak_planks"}


def test_schematic_round_trip(tmp_path):
    path = write_sample_schematic(tmp_path / "sample.schem")
    schematic = nbtlib.load(path, gzipped=True)
    assert (schematic["Width"], schematic["Height"], schematic["Length"]) == (3, 4, 3)
    palette = schematic["Palette"]
    block_data = list(schematic["BlockData"])
    assert block_data.count(palette["minecraft:stone"]) == 9
    assert block_data.count(palette["minecraft:oak_planks"]) == 3
    assert len(block_data) == 36

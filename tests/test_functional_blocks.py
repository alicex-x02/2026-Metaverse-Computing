import pytest

from src.minecraft.block_data import BlockData, read_schematic, write_schematic
from src.minecraft.functional_blocks import (
    DIRECTIONS,
    connected_state,
    door_pair,
    functional_report,
    resolve,
    stair_shape,
    valid_state,
    validate_door,
)
from src.minecraft.mock_world import MockWorld


def test_wood_plug_replaced_with_two_consistent_door_halves(tmp_path):
    blocks = {(3, 0, 4): "minecraft:stone", (3, 1, 4): "minecraft:oak_planks", (3, 2, 4): "minecraft:oak_planks"}
    pair = door_pair(blocks, (3, 1, 4), "minecraft:oak_door", "north")
    blocks.update(pair)
    assert not validate_door(blocks, (3, 1, 4)) and not validate_door(blocks, (3, 2, 4))
    assert functional_report(blocks)["valid_door_count"] == 1
    world = MockWorld()
    world.blocks = blocks
    p = tmp_path / "functional.schem"
    write_schematic(BlockData.from_mock_world(world, (7, 7, 7)), p)
    assert read_schematic(p).to_mock_world().blocks == blocks
    blocks[(3, 2, 4)] = resolve("minecraft:oak_door", half="upper", facing="east")
    assert validate_door(blocks, (3, 1, 4)) == ["inconsistent door halves"]


def test_door_checks_both_approaches_and_support():
    blocks = {(3, 0, 4): "minecraft:stone", (3, 2, 3): "minecraft:stone"}
    with pytest.raises(ValueError, match="approach clearance"):
        door_pair(blocks, (3, 1, 4), "minecraft:oak_door", "north")
    with pytest.raises(ValueError, match="supporting"):
        door_pair({}, (3, 1, 4), "minecraft:oak_door", "north")


def test_window_connects_to_adjacent_panes_and_frame():
    blocks = {(2, 1, 2): "minecraft:stone", (3, 1, 2): "minecraft:glass", (4, 1, 2): "minecraft:glass"}
    for p in [(3, 1, 2), (4, 1, 2)]:
        blocks[p] = resolve("minecraft:glass_pane")
    blocks[(3, 1, 2)] = connected_state(blocks, (3, 1, 2))
    blocks[(4, 1, 2)] = connected_state(blocks, (4, 1, 2))
    assert "east=true" in blocks[(3, 1, 2)] and "west=true" in blocks[(4, 1, 2)]
    assert functional_report(blocks)["valid_window_region_count"] == 1
    blocks.pop((2, 1, 2))
    assert not functional_report(blocks)["valid"]


@pytest.mark.parametrize(("neighbor", "shape"), [("north", "outer_right"), ("south", "inner_right")])
def test_stair_orientation_shapes_and_slab_state(neighbor, shape):
    p = (4, 3, 4)
    dx, dy, dz = DIRECTIONS[neighbor]
    q = 4 + dx, 3 + dy, 4 + dz
    blocks = {p: resolve("minecraft:stone_brick_stairs", facing="north"),
              q: resolve("minecraft:stone_brick_stairs", facing="east")}
    assert stair_shape(blocks, p, "north", "bottom") == shape
    assert f"shape={shape}" in connected_state(blocks, p)
    assert not valid_state("minecraft:oak_stairs[facing=up]")
    assert valid_state(resolve("minecraft:smooth_stone_slab", type="top"))
    with pytest.raises(ValueError, match="Invalid Java"):
        resolve("minecraft:stone_brick_slab", type="side")

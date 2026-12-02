import nbtlib
import numpy as np

from src.minecraft.block_data import BlockData, read_schematic, split_block_state
from src.minecraft.mock_world import write_sample_schematic


def test_sample_schematic_npz_round_trip(tmp_path):
    sample = write_sample_schematic(tmp_path / "sample.schem")
    blocks = read_schematic(sample)
    assert blocks.dimensions == (3, 4, 3)
    assert blocks.material_distribution() == {"minecraft:stone": 9, "minecraft:oak_planks": 3}
    path = tmp_path / "blocks.npz"
    blocks.save_npz(path)
    np.testing.assert_array_equal(BlockData.load_npz(path).coordinates, blocks.coordinates)


def test_schematic_varint_index_orientation_and_block_state(tmp_path):
    # x=1, y=1, z=0 has x-fastest index 5. Palette ID 130 takes two bytes.
    document = nbtlib.File({
        "Version": nbtlib.Int(2), "Width": nbtlib.Short(2),
        "Height": nbtlib.Short(2), "Length": nbtlib.Short(2),
        "Offset": nbtlib.IntArray([5, 10, 15]),
        "Palette": nbtlib.Compound({"minecraft:air": nbtlib.Int(0),
                                    "minecraft:oak_log[axis=y]": nbtlib.Int(130)}),
        "BlockData": nbtlib.ByteArray([0, 0, 0, 0, 0, -126, 1, 0, 0]),
    }, root_name="Schematic")
    path = tmp_path / "state.schem"
    document.save(path, gzipped=True)
    blocks = read_schematic(path)
    world = blocks.to_mock_world()
    assert set(world.blocks) == {(6, 11, 15)}
    assert split_block_state(world.get_block((6, 11, 15))) == ("minecraft:oak_log", {"axis": "y"})
    world.set_block((6, 11, 15), "minecraft:oak_log[axis=z]")
    edited = BlockData.from_mock_world(world, blocks.dimensions, blocks.offset)
    assert edited.to_mock_world().get_block((6, 11, 15)) == "minecraft:oak_log[axis=z]"

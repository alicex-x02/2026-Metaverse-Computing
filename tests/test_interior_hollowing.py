import pytest

from src.minecraft.block_data import BlockData
from src.minecraft.interior import interior_mask
from src.minecraft.mock_world import MockWorld


def volume(mode):
    world = MockWorld()
    for x in range(1, 8):
        for y in range(1, 8):
            for z in range(1, 8):
                shell = min(x, y, z) == 1 or max(x, y, z) == 7
                if (shell or mode == "solid") and not (mode == "leak" and (x, y, z) == (4, 4, 1)):
                    world.set_block((x, y, z), "minecraft:stone")
    return BlockData.from_mock_world(world, (10, 10, 10))


@pytest.mark.parametrize(("mode", "status"), [
    ("solid", "eligible"), ("empty", "already_clear"), ("leak", "uncertain_enclosure"),
])
def test_enclosure_hollowing_and_protection(mode, status):
    mask = interior_mask(volume(mode))
    assert mask.status == status
    assert not (mask.protected & mask.removal).any()
    assert mask.protected[4, 7, 4] and mask.protected[4, 1, 4]
    assert bool(mask.removal[4, 4, 4]) is (mode == "solid")

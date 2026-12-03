from src.minecraft.functional_blocks import door_pair, resolve
from src.minecraft.interior import navigation


def test_external_entry_closed_open_and_blocked():
    blocks = {(3, 0, z): "minecraft:stone" for z in range(1, 6)}
    blocks.update(door_pair(blocks, (3, 1, 3), "minecraft:oak_door", "north"))
    start, end = (3, 1, 2), (3, 1, 4)
    closed = navigation(blocks, (7, 7, 7), start, end)
    opened = navigation(blocks, (7, 7, 7), start, end, open_wooden_doors=True)
    assert not closed["reachable"]
    assert opened["reachable"] and opened["path_length"] == 2
    blocks[(3, 2, 4)] = "minecraft:stone"
    assert not navigation(blocks, (7, 7, 7), start, end, open_wooden_doors=True)["reachable"]


def test_straight_stair_rise_respects_facing():
    start, end = (3, 1, 2), (4, 2, 2)
    blocks = {(3, 0, 2): "minecraft:stone", (4, 1, 2): resolve("minecraft:oak_stairs", facing="east")}
    assert navigation(blocks, (7, 7, 7), start, end)["reachable"]
    blocks[(4, 1, 2)] = resolve("minecraft:oak_stairs", facing="west")
    assert not navigation(blocks, (7, 7, 7), start, end)["reachable"]

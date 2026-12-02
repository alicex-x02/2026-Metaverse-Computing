"""In-memory block storage and an offline schematic fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory

from mcschematic import MCSchematic, Version

Position = tuple[int, int, int]


class MockWorld:
    def __init__(self) -> None:
        self.blocks: dict[Position, str] = {}

    def set_block(self, position: Position, block_id: str) -> None:
        self.blocks[position] = block_id

    def get_block(self, position: Position) -> str:
        return self.blocks.get(position, "minecraft:air")


def write_sample_schematic(destination: Path) -> Path:
    """Export a three-block marker on a 3×3 stone foundation."""
    world = MockWorld()
    for x in range(3):
        for z in range(3):
            world.set_block((x, 0, z), "minecraft:stone")
    for y in range(1, 4):
        world.set_block((1, y, 1), "minecraft:oak_planks")

    schematic = MCSchematic()
    for position, block_id in world.blocks.items():
        schematic.setBlock(position, block_id)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        schematic.save(temp_dir, destination.stem, Version.JE_1_21_4)
        (Path(temp_dir) / destination.name).replace(destination)
    return destination


if __name__ == "__main__":
    print(write_sample_schematic(Path("outputs/schematics/smoke_test.schem")))

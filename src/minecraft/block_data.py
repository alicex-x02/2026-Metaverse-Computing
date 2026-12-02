"""Sparse block positions and canonical Minecraft state strings."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import nbtlib
import numpy as np

from src.minecraft.mock_world import MockWorld, Position

AIR = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}


def split_block_state(state: str) -> tuple[str, dict[str, str]]:
    block_id, bracket, properties = state.partition("[")
    if not bracket:
        return block_id, {}
    if not properties.endswith("]"):
        raise ValueError(f"Invalid block state: {state}")
    return block_id, dict(part.split("=", 1) for part in properties[:-1].split(","))


@dataclass
class BlockData:
    coordinates: np.ndarray  # N×3, local x, y, z with Y up
    palette_indices: np.ndarray  # N indices into palette
    palette: tuple[str, ...]  # namespaced block IDs with optional [key=value,...] states
    dimensions: Position
    offset: Position = (0, 0, 0)

    def to_mock_world(self) -> MockWorld:
        world = MockWorld()
        for xyz, index in zip(self.coordinates, self.palette_indices, strict=True):
            position = tuple(int(value) + shift for value, shift in zip(xyz, self.offset, strict=True))
            world.set_block(position, self.palette[int(index)])
        return world

    @classmethod
    def from_mock_world(cls, world: MockWorld, dimensions: Position, offset: Position = (0, 0, 0)) -> "BlockData":
        palette = {}
        coordinates, indices = [], []
        for position, state in world.blocks.items():
            if split_block_state(state)[0] in AIR:
                continue
            local = tuple(value - shift for value, shift in zip(position, offset, strict=True))
            if not all(0 <= value < size for value, size in zip(local, dimensions, strict=True)):
                raise ValueError(f"Block {position} is outside the volume")
            coordinates.append(local)
            indices.append(palette.setdefault(state, len(palette)))
        return cls(np.array(coordinates, dtype=np.int32).reshape(-1, 3),
                   np.array(indices, dtype=np.int32), tuple(palette), dimensions, offset)

    def material_distribution(self) -> dict[str, int]:
        counts = Counter()
        for index, count in enumerate(np.bincount(self.palette_indices, minlength=len(self.palette))):
            if count:
                counts[split_block_state(self.palette[index])[0]] += int(count)
        return dict(counts)

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(path, coordinates=self.coordinates, palette_indices=self.palette_indices,
                            palette=np.asarray(self.palette, dtype=str), dimensions=self.dimensions,
                            offset=self.offset)

    @classmethod
    def load_npz(cls, path: Path) -> "BlockData":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["coordinates"], data["palette_indices"], tuple(data["palette"].tolist()),
                       tuple(data["dimensions"].tolist()), tuple(data["offset"].tolist()))


def _decode_varints(data: np.ndarray, length: int) -> np.ndarray:
    if len(data) == length and not np.any(data & 128):
        return data.astype(np.int32)
    values = np.empty(length, dtype=np.int32)
    number = shift = index = 0
    for byte in data.tolist():
        number |= (byte & 127) << shift
        if byte & 128:
            shift += 7
            if shift >= 35:
                raise ValueError("Schematic contains an invalid VarInt")
        else:
            if index == length or number > 0x7FFFFFFF:
                raise ValueError("Schematic block data disagrees with dimensions or palette")
            values[index] = number
            index += 1
            number = shift = 0
    if shift or index != length:
        raise ValueError("Schematic block data is incomplete")
    return values


def read_schematic(path: Path) -> BlockData:
    document = nbtlib.load(path, gzipped=True)
    root = document.get("Schematic", document)
    version = int(root["Version"])
    width, height, depth = (int(root[key]) for key in ("Width", "Height", "Length"))
    if min(width, height, depth) < 1:
        raise ValueError("Schematic has invalid dimensions")
    if version == 2:
        palette_tag, block_tag = root["Palette"], root["BlockData"]
    elif version == 3:
        palette_tag, block_tag = root["Blocks"]["Palette"], root["Blocks"]["Data"]
    else:
        raise ValueError(f"Unsupported Sponge Schematic version: {version}")

    entries = sorted((int(index), str(state)) for state, index in palette_tag.items())
    if not entries or len({index for index, _ in entries}) != len(entries) or entries[0][0] < 0:
        raise ValueError("Invalid schematic palette")
    palette_ids = np.asarray([index for index, _ in entries], dtype=np.int32)
    palette = tuple(state for _, state in entries)
    values = _decode_varints(np.asarray(block_tag, dtype=np.int8).view(np.uint8), width * height * depth)
    indices = np.searchsorted(palette_ids, values)
    if np.any(indices == len(entries)) or np.any(palette_ids[indices] != values):
        raise ValueError("Schematic block data refers to an unknown palette entry")
    is_solid = np.asarray([split_block_state(state)[0] not in AIR for state in palette])
    flat = np.flatnonzero(is_solid[indices])
    y, remainder = np.divmod(flat, width * depth)
    z, x = np.divmod(remainder, width)
    offset = tuple(int(value) for value in root.get("Offset", (0, 0, 0)))
    if len(offset) != 3:
        raise ValueError("Invalid schematic offset")
    return BlockData(np.column_stack((x, y, z)).astype(np.int32), indices[flat].astype(np.int32),
                     palette, (width, height, depth), offset)


def write_schematic(data: BlockData, path: Path, data_version: int = 3105) -> None:
    """Write Sponge v2 while preserving the declared dimensions and local origin."""
    air = "minecraft:air"
    states = (air, *(state for state in data.palette if state != air))
    palette = {name: index for index, name in enumerate(states)}
    volume = np.zeros(data.dimensions[::-1], dtype=np.int32).transpose(2, 1, 0)
    volume[tuple(data.coordinates.T)] = [palette[data.palette[i]] for i in data.palette_indices]
    flat = volume.transpose(1, 2, 0).ravel()  # x fastest, then z, then y
    if len(palette) <= 128:
        encoding = flat.astype(np.uint8)
    else:
        encoding = bytearray()
        for value in flat.tolist():
            while value >= 128:
                encoding.append((value & 127) | 128)
                value >>= 7
            encoding.append(value)
        encoding = np.frombuffer(encoding, dtype=np.uint8)
    width, height, depth = data.dimensions
    nbtlib.File({
        "Version": nbtlib.Int(2), "DataVersion": nbtlib.Int(data_version),
        "Width": nbtlib.Short(width), "Height": nbtlib.Short(height), "Length": nbtlib.Short(depth),
        "Offset": nbtlib.IntArray(data.offset), "PaletteMax": nbtlib.Int(len(palette)),
        "Palette": nbtlib.Compound({name: nbtlib.Int(index) for name, index in palette.items()}),
        "BlockData": nbtlib.ByteArray(encoding.view(np.int8)),
    }, root_name="Schematic").save(path, gzipped=True)

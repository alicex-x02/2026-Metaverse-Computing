"""Read the Minecraft 1.19.2 Anvil save and verify every exhibition cell."""

import gzip
import io
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path

import nbtlib
import numpy as np

from scripts.deploy_m20 import REPORT
from src.experiments.artifacts import load_json, write_json
from src.minecraft.block_data import AIR
from src.minecraft.deployment import difference, expected_tiles


def palette_indices(palette_size, words):
    if palette_size == 1:
        return np.zeros((16, 16, 16), dtype=np.uint16)
    bits = max(4, (palette_size-1).bit_length())
    stride = 64//bits
    cells = np.arange(4096, dtype=np.uint64)
    packed = np.asarray(words, dtype=np.int64).view(np.uint64)
    if len(packed) != (4096+stride-1)//stride:
        raise ValueError("Saved section uses unexpected block packing.")
    indices = (packed[cells//stride] >> (bits*(cells%stride))) & ((1 << bits)-1)
    if np.any(indices >= palette_size):
        raise ValueError("Saved section has an invalid palette index.")
    return indices.reshape(16, 16, 16)


class Save:
    def __init__(self, folder):
        self.folder = folder
        self.chunks = lru_cache(maxsize=256)(self.read_chunk)

    def read_chunk(self, x, z):
        path = self.folder/"region"/f"r.{x//32}.{z//32}.mca"
        with path.open("rb") as stream:
            stream.seek(4*((x%32)+32*(z%32)))
            offset = int.from_bytes(stream.read(3), "big")
            sectors = int.from_bytes(stream.read(1), "big")
            if offset < 2 or not sectors:
                raise ValueError(f"Saved exhibition chunk {x},{z} is missing.")
            stream.seek(4096*offset)
            size = int.from_bytes(stream.read(4), "big")
            if not 1 < size <= sectors*4096-4:
                raise ValueError(f"Invalid saved chunk record length for {x},{z}.")
            kind = int.from_bytes(stream.read(1), "big")
            payload = stream.read(size-1)
        decoders = {1: gzip.decompress, 2: zlib.decompress, 3: bytes}
        if kind not in decoders:
            raise ValueError(f"Unsupported saved chunk compression {kind}.")
        data = nbtlib.File.parse(io.BytesIO(decoders[kind](payload)))
        if (int(data["DataVersion"]) != 3120 or (int(data["xPos"]), int(data["zPos"])) != (x,z)):
            raise ValueError("Saved region does not match expected chunk identity.")
        sections = {}
        for section in data["sections"]:
            if "block_states" not in section:
                continue
            state = section["block_states"]
            palette = [(str(row["Name"]), {str(k): str(v) for k,v in row.get("Properties", {}).items()})
                       for row in state["palette"]]
            sections[int(section["Y"])] = (palette, palette_indices(len(palette), state.get("data", [])))
        return sections

    def snapshot(self, origin, size):
        result = {}
        x,y,z = origin
        x1,y1,z1 = [start+extent for start,extent in zip(origin, size, strict=True)]
        for cx in range(x//16, (x1-1)//16+1):
            for cz in range(z//16, (z1-1)//16+1):
                sections = self.chunks(cx,cz)
                for sy in range(y//16, (y1-1)//16+1):
                    if sy not in sections:
                        continue
                    palette, indices = sections[sy]
                    oy, oz, ox = sy*16, cz*16, cx*16
                    ys, zs, xs = max(y,oy), max(z,oz), max(x,ox)
                    cells = indices[ys-oy:min(y1,oy+16)-oy, zs-oz:min(z1,oz+16)-oz, xs-ox:min(x1,ox+16)-ox]
                    solid = np.array([state[0] not in AIR for state in palette])
                    for ly,lz,lx in np.argwhere(solid[cells]):
                        result[(xs+int(lx), ys+int(ly), zs+int(lz))] = palette[cells[ly,lz,lx]]
        return result


def inspect_save(manifest):
    folder = Path(manifest["world"]["save_folder"])
    save = Save(folder)
    results = {}
    for slot in manifest["slots"]:
        offsets = Counter()
        materials = Counter()
        for _, origin, span, expected in expected_tiles(slot):
            observed = save.snapshot(origin, span)
            offsets.update(dict(zip(("missing", "extra", "wrong_id", "wrong_state"),
                                    map(len, difference(expected, observed)), strict=True)))
            materials.update(state[0] for state in observed.values())
        results[slot["condition"]] = {**offsets, "verified": not any(offsets.values()), "occupied": materials.total(),
                                       "materials": dict(materials), "expected": slot["source_blocks"]}
    return {"source": str(folder), "conditions": results}


def main():
    report = inspect_save(load_json(REPORT/"deployment_manifest.json"))
    write_json(REPORT/"saved_world_validation.json", report)
    results = report["conditions"]
    for name,row in results.items():
        print(name, row["occupied"], row["verified"])
    if any(not row["verified"] for row in results.values()):
        raise SystemExit("The current Anvil save has incomplete block data.")


if __name__ == "__main__":
    main()

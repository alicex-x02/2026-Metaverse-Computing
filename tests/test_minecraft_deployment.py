from collections import Counter

import numpy as np
import pytest

from src.experiments.artifacts import sha256_file
from src.minecraft.block_data import BlockData, write_schematic
from src.minecraft.deployment import (
    artifact,
    deploy,
    difference,
    fill_tile,
    layout,
    tiles,
)
from src.minecraft.live import block_state, state_matches


class TestWorld:
    __test__ = False

    def __init__(self, initial=()):
        self.blocks = {point: block_state(state) for point, state in initial}
        self.writes = Counter()
        self.disconnect_once = False

    def snapshot(self, origin, size):
        return {point: block for point, block in self.blocks.items()
                if all(low <= i < low + extent for i, low, extent in zip(point, origin, size, strict=True))}

    def write(self, pending):
        results = []
        for point, state in pending:
            self.writes[point] += 1
            self.blocks[point] = block_state(state)
            if self.disconnect_once:
                self.disconnect_once = False
                raise OSError("connection dropped after the first cell")
            results.append((True, 1))
        return results


def test_npz_and_schematic_keep_states_and_normalize_coordinates(tmp_path):
    states = ("minecraft:oak_log[axis=x]", "minecraft:stone")
    block = BlockData(np.array([[2, 3, 4], [3, 4, 6]], dtype=np.int32), np.array([0, 1]), states, (5, 6, 8))
    npz = tmp_path / "state.npz"
    schematic = tmp_path / "state.schem"
    block.save_npz(npz)
    write_schematic(block, schematic)
    expected = ({(0, 0, 0): states[0], (1, 1, 2): states[1]}, (2, 2, 3))
    assert artifact(npz) == artifact(schematic) == expected
    plan = layout({"origin": [10, 20], "max_blocks": 2, "spacing": 22, "aisle": 28, "scene": "test",
                   "resolution": 64}, source=npz)
    assert plan["slots"][0]["xz"] == [10, 20]
    assert plan["slots"][0]["sign_xz"] == [11, 16]
    assert plan["slots"][0]["source_blocks"] == 2


def test_partial_write_is_resumed_without_rewriting_existing_match(monkeypatch):
    monkeypatch.setattr("src.minecraft.deployment.time.sleep", lambda _: None)
    world = TestWorld()
    world.disconnect_once = True
    expected = {(0, 0, 0): "minecraft:stone", (1, 0, 0): "minecraft:oak_log[axis=x]"}
    stats = {"http_write_batches": 0, "transmitted_blocks": 0, "write_errors": []}
    fill_tile(world, (0, 0, 0), (3, 1, 1), expected, 2, stats)
    assert world.writes == {(0, 0, 0): 1, (1, 0, 0): 1}
    assert not any(difference(expected, world.blocks))
    assert len(stats["write_errors"]) == 1


def test_collision_stops_before_any_write_and_validation_distinguishes_state():
    world = TestWorld([((0, 0, 0), "minecraft:oak_log[axis=z]"), ((2, 0, 0), "minecraft:gold_block")])
    wanted = {(0, 0, 0): "minecraft:oak_log[axis=x]", (1, 0, 0): "minecraft:stone"}
    assert difference(wanted, world.blocks) == ({(1, 0, 0)}, {(2, 0, 0)}, set(), {(0, 0, 0)})
    with pytest.raises(ValueError, match="No blocks overwritten"):
        fill_tile(world, (0, 0, 0), (3, 1, 1), wanted, 2, {})
    assert not world.writes
    assert state_matches("minecraft:oak_log", world.blocks[(0, 0, 0)])
    with pytest.raises(ValueError, match="Duplicate"):
        block_state("minecraft:oak_log[axis=x,axis=y]")


def test_tiles_cover_edge_cells_once():
    pieces = list(tiles((20, -60, 40), (26, 24, 25)))
    assert len(pieces) == 4
    assert pieces[-1] == ("24,0,24", (44, -60, 64), (2, 24, 1))
    assert sum(w * h * d for _, _, (w, h, d) in pieces) == 26 * 24 * 25


def test_a_verified_slot_repairs_only_now_missing_cells(tmp_path, monkeypatch):
    monkeypatch.setattr("src.minecraft.deployment.time.sleep", lambda _: None)
    source = tmp_path / "building.npz"
    BlockData(np.array([[0, 0, 0], [1, 0, 0]]), np.array([0, 0]), ("minecraft:stone",), (2, 1, 1)).save_npz(source)
    slot = {"source": str(source), "source_sha256": sha256_file(source), "origin": [0, 0, 0],
            "size": [2, 1, 1], "started_tiles": ["0,0,0"], "source_blocks": 2,
            "slot": "r1c1", "condition": "baseline", "sign": [0, 0, -4],
            "method": "baseline", "model": None, "sam": False, "agent_version": None,
            "validation": {"verified": True}}
    world = TestWorld([((0, 0, 0), "minecraft:stone")])
    world.validate_palette = lambda *_: None
    world.sign_text = lambda _: None
    world.write_sign = lambda *_: None
    report = deploy(world, {"slots": [slot]}, slot, tmp_path / "manifest.json", 2)
    assert report["verified"]
    assert world.writes == {(1, 0, 0): 1}

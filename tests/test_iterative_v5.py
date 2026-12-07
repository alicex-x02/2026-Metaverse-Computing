from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.recover_v5_checkpoint import publish
from src.agents.grounding.iterative_v5 import camera_agreement, fuse, sam_candidates
from src.agents.grounding.semantic_v4 import RegisteredView
from src.agents.observation.registered_v5 import CropMap, Observer
from src.agents.refinement_v5 import (
    checkpoint_stage,
    commit_checkpoint,
    initialize,
    restore,
    select,
    stop_reason,
)
from src.experiments.artifacts import sha256_file, write_json
from src.minecraft.block_data import BlockData


def blocks(kind="minecraft:stone"):
    return BlockData(np.array([[0, 0, 0], [1, 2, 1]], dtype=np.int32), np.array([0, 0]), (kind,), (3, 4, 4))


def test_exact_crop_letterbox_inverse_and_non_square():
    transform = CropMap((14, 7), (3, 2, 10, 5), 2, (1, 2, 3, 4))
    raw = np.arange(98).reshape(7, 14)
    view = transform.apply(raw)
    assert view.shape[::-1] == transform.size
    for point in [(3, 2), (9, 4), (5, 3)]:
        normalized = transform.normalized_from_parent(point)
        assert transform.parent_from_normalized(normalized) == point
        x, y = (int(s*n) for s,n in zip(transform.size, normalized, strict=True))
        assert view[y, x] == raw[point[1], point[0]]
    with pytest.raises(ValueError, match="letterbox"):
        transform.parent_from_normalized((0, 1))
    assert CropMap((14, 7), (0, 0, 14, 7)).parent_from_normalized((1, 1)) == (13, 6)


def test_registered_target_pixel_maps_to_parent(tmp_path):
    data = blocks()
    observer = Observer(tmp_path, data, {}, "fixture")
    _, parent = observer.parent("front")
    path, local, transform, info = observer.observe("front", "c01", {(1, 2, 1)}, True)
    code = np.ravel_multi_index((1, 2, 1), data.dimensions) + 1
    y, x = np.argwhere(local.pixels == code)[0]
    nx, ny = (x + .5)/local.pixels.shape[1], (y + .5)/local.pixels.shape[0]
    px, py = transform.parent_from_normalized((nx, ny))
    assert parent.pixels[py, px] == local.pixels[y, x] == code
    assert info["image_sha256"] == sha256_file(path)


def test_checkpoint_parent_and_resume_preserve_memory(tmp_path):
    identity = {"fixture": "exact"}
    memory = initialize({"C1": {"presence": "present", "structural_role": "main_wall", "semantic_type": "wall"}})
    zero, stage = checkpoint_stage(tmp_path, 0)
    base = commit_checkpoint(stage, zero, blocks(), memory, {"identity": identity, "status": "initial"})
    _, restored, _ = restore(zero, identity)
    restored["tasks"]["C1"]["history"].append({"status": "rejected"})
    one, draft = checkpoint_stage(tmp_path, 1)
    accepted = commit_checkpoint(draft, one, blocks("minecraft:bricks"), restored, {
        "identity": identity, "status": "accepted", "input_sha256": base["output_sha256"]})
    data, state, parent = restore(one, identity)
    assert parent["input_sha256"] == sha256_file(zero / "block_data.npz")
    assert data.palette == ("minecraft:bricks",) and state["tasks"]["C1"]["history"]
    assert accepted["output_sha256"] != base["output_sha256"]
    reject, rejected_stage = checkpoint_stage(tmp_path, 2)
    commit_checkpoint(rejected_stage, reject, data, state, {"identity": identity, "status": "rolled_back"},
                      source=one / "block_data.npz")
    assert sha256_file(reject / "block_data.npz") == accepted["output_sha256"]
    with pytest.raises(FileExistsError):
        commit_checkpoint(Path("unused"), one, data, state, {})


def test_new_view_and_state_needed_for_sam_fusion():
    point = (1, 1, 1)
    first = {"geometry": [point], "sam": [point], "view": "front", "state_sha256": "a", "occupancy_sha256": "stable"}
    repeated = {**first}
    opposite = {**first, "view": "right"}
    assert not camera_agreement(["front", "front"])
    assert not fuse([first, repeated], set(), {point}, "stable", "a", set())["independent"]
    assert fuse([first, opposite], set(), {point}, "stable", "a", set())["independent"] == {point}
    updated = fuse([first, opposite], {point}, {point}, "stable", "b", set())
    assert updated["geo"] == {point} and not updated["sam"]
    assert not fuse([first], {point}, {point}, "changed", "b", set())["geo"]


def test_dynamic_task_priorities_and_stopping():
    comp = {name: {"presence": "present", "structural_role": role, "semantic_type": "wall"}
            for name, role in (("b", "main_wall"), ("a", "raised_wall"), ("c", "main_roof"))}
    memory = initialize(comp)
    assert select(memory) == ["b", "c", "a"]
    memory["tasks"]["b"]["status"] = "completed"
    memory["tasks"]["c"]["attempts"] = 2
    assert select(memory) == ["a"]
    memory["no_progress"] = 2
    assert stop_reason(memory, 2, 5, early=True) == "two_rounds_without_quality_or_new_grounding"
    assert stop_reason(memory, 2, 5, early=False, budget=True) == "budget_exhausted"


def test_publish_sealed_checkpoint_after_filesystem_interruption(tmp_path, monkeypatch):
    original_rename = Path.rename

    def interrupted(path, dest):
        if path.name.startswith(".iteration_"):
            raise PermissionError("fixture simulated Windows file lock")
        return original_rename(path, dest)

    result, stage = checkpoint_stage(tmp_path, 0)
    identity = {"fixture": "exact"}
    write_json(tmp_path / "run_manifest.json", {"identity": identity})
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "rename", interrupted)
        with pytest.raises(PermissionError):
            commit_checkpoint(stage, result, blocks(), {}, {
                "identity": identity, "status": "initial", "number": 0, "path": str(result)})
    assert not result.exists()
    assert publish(stage) == result
    assert restore(result, identity)[0].palette == ("minecraft:stone",)


def test_sam_alternative_respects_prompt_after_rejection(tmp_path):
    window = np.zeros((12, 12), dtype=np.int32)
    window[3:8, 3:8] = 1 + np.arange(25).reshape(5, 5)
    raw = np.zeros_like(window)
    raw[2:4, 2:4] = 255
    alternative = (window > 0).astype(np.uint8) * 255
    Image.fromarray(raw.astype(np.uint8)).save(tmp_path / "raw.png")
    Image.fromarray(alternative).save(tmp_path / "alt.png")
    metadata = {"mask": "raw.png", "mask_sha256": sha256_file(tmp_path / "raw.png"),
                "alternatives": [{"path": "alt.png", "sha256": sha256_file(tmp_path / "alt.png")}],
                "opening": False, "label": "fixture"}
    result, status = sam_candidates(tmp_path, metadata, RegisteredView(window, {"dimensions_xyz": [3, 3, 3]}),
                                    {"box": [2, 2, 8, 8], "points": [[5, 5, 1]]})
    assert status[0]["reason"] == "positive_point_outside_mask"
    assert status[1]["accepted"] and np.array_equal(result, alternative > 0)

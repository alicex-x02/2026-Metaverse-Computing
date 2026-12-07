from collections import defaultdict

import numpy as np
import pytest

from src.agents.editing_v4 import Transactions
from src.agents.grounding.semantic_v4 import (
    RegisteredView,
    filter_mask,
    opening_hypothesis,
    pixel_prompt,
)
from src.agents.semantic_first_agent import adjudicate
from src.agents.semantic_v4 import (
    ONTOLOGY,
    Localization,
    Perception,
    material_candidates,
    registry,
)
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger

STONE = "minecraft:stone_bricks"
APPEARANCE = {"material_family": "stone_masonry", "observed_color": "pale masonry", "tone": "pale",
              "hue": "other", "opacity_requirement": "opaque", "texture_character": "masonry", "uncertainty": "medium"}
LIMITS = {"max_per_component": 64, "max_material_total": 80, "replaceable_sources": {"wall": [STONE]}}


def records(names):
    return [{"name": name, "shape": "arch", "structural_role": "opening", "appearance": APPEARANCE,
             "evidence_ids": ["reference_01"]} for name in names]


def test_ontology_and_stable_semantic_tasks_without_geometry():
    components = [{"category": key, "presence": "present" if key == "window" else "not_observable",
                   "instances": records(("right arch", "left arch")) if key == "window" else [], "reason": "test"}
                  for key in ONTOLOGY]
    p = Perception(building_type="fixture", components=components)
    entries, tasks = registry(p, {"reference_01"})
    assert [entry["name"] for entry in entries.values()] == ["left arch", "right arch"]
    assert len(tasks) == 2 and {row["semantic_type"] for row in tasks} == {"window"}
    with pytest.raises(ValueError, match="exactly once"):
        Perception(building_type="fixture", components=components[:-1])


def test_normalized_prompt_and_wall_leak_rejected():
    row = Localization(instance_id="C004_I001", view="front", box=[.2, .2, .8, .8], positive=[.5, .5],
                       negative=[[.1, .1]], confidence="high", evidence="dark arch")
    prompt = pixel_prompt(row.box, row.positive, row.negative, (32, 32))
    view = RegisteredView(np.zeros((32, 32), dtype=int), {"dimensions_xyz": [2, 2, 2]})
    assert filter_mask(np.ones((32, 32), dtype=bool), view, prompt, opening=True)[1] == "mask_leaks_outside_localization"
    with pytest.raises(ValueError, match="strictly|positive"):
        Localization.model_validate({**row.model_dump(), "positive": [.05, .1]})


def test_lift_assigns_visible_coordinate_only():
    view = RegisteredView(np.array([[0, 2], [2, 2]]), {"dimensions_xyz": [2, 2, 2]})
    assert view.lift(np.ones((2, 2), dtype=bool)) == {(0, 0, 1)}
    with pytest.raises(ValueError, match="Mask size"):
        view.lift(np.ones((3, 2), dtype=bool))


def test_independent_3d_acceptance_requires_two_distinct_views():
    a, b, c = (0, 0, 1), (0, 0, 2), (0, 0, 3)
    votes = defaultdict(set, {a: {"front", "right"}, b: {"right"}, c: {"front", "right"}})
    assert adjudicate({a, b, c}, votes, {c}, "main_wall") == {a}
    assert adjudicate({a, b}, votes, set(), "opening") == set()


def test_opening_with_empty_cells_and_two_block_door():
    # Front view at Z=1, projected at ten pixels per cell. The center of the wall is air.
    camera = {"dimensions_xyz": [5, 5, 4], "basis_xyz": [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
              "camera_direction": [0, 0, -1], "scale": 10, "screen_signs": [1, -1], "pixel_origin": [5, 55]}
    pixels = np.zeros((60, 60), dtype=int)
    expected = {(2, 1, 1), (2, 2, 1)}
    occupied = {(x, y, 1): STONE for x in range(1, 4) for y in range(4) if (x, y, 1) not in expected}
    for p in occupied:
        x, y, _ = p
        pixels[53-y*10:58-y*10, 3+x*10:8+x*10] = np.ravel_multi_index(p, (5, 5, 4)) + 1
    mask = np.zeros_like(pixels, dtype=bool)
    mask[34:47, 24:27] = True
    hypothesis = opening_hypothesis(RegisteredView(pixels, camera), mask, {"box": [19, 32, 31, 48]}, occupied, "door")
    assert hypothesis["verified"] and hypothesis["cells"] == expected
    tx = Transactions(occupied, set(), LIMITS)
    assert tx.functional("C005_I001", "door", "minecraft:oak_door", hypothesis)["status"] == "validated"
    assert "half=lower" in tx.blocks[(2, 1, 1)] and "half=upper" in tx.blocks[(2, 2, 1)]


def test_structured_material_and_protected_interior_rollback():
    row = {"appearance": APPEARANCE, "presence": "present", "evidence_ids": ["reference_01"], "structural_role": "main_wall"}
    assert material_candidates(row, {f"minecraft:{m}" for m in ("white_concrete", "light_gray_concrete", "stone_brick_stairs")}) == [
        "minecraft:light_gray_concrete", "minecraft:white_concrete"]
    protected, inner = (0, 0, 0), (1, 0, 0)
    tx = Transactions({protected: STONE, inner: STONE}, {protected}, LIMITS)
    assert tx.material("wall", "minecraft:white_concrete", {protected, inner}, "wall")["changed"] == 1
    assert tx.blocks[protected] == STONE and tx.blocks[inner] == "minecraft:white_concrete"
    assert tx.commit("interior", "interior", {protected: None}, {inner}, "unsafe")["status"] == "rejected"


def test_interior_removal_preserves_protected_shell_and_route(monkeypatch):
    monkeypatch.setattr("src.agents.editing_v4.navigation", lambda *args, **opts: {"reachable": True})
    protected, inner, support = (0, 0, 0), (1, 0, 0), (2, 0, 0)
    tx = Transactions({p: STONE for p in (protected, inner, support, (2, 1, 0))}, {protected}, LIMITS)
    route = {"start": [0, 1, 1], "end": [2, 1, 1], "open": {"reachable": True}}
    outcome = tx.hollow({protected, inner, support}, set(), [route], (3, 4, 3), 8)
    assert outcome["removed"] == 1 and inner not in tx.blocks
    assert tx.blocks[protected] == tx.blocks[support] == STONE


def test_v4_ledger_preserves_caps_and_rejects_unapproved_models(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    common = {"operation": "test", "run": "fixture", "model": "gpt-6-luna"}
    with pytest.raises(ValueError, match="historical cumulative"):
        ledger.reserve(amount=.01, phase="v4_perception", **common)
    ledger.reserve(amount=.01, phase="debug", **common)
    ledger.reserve(amount=.01, phase="v2_debug", **common)
    ledger.reserve(amount=.01, phase="v3_development", **common)
    ledger.apply_m13_authorization()
    ledger.reserve(amount=.09, phase="v4_perception", **common)
    with pytest.raises(ValueError, match="before any HTTP"):
        ledger.reserve(amount=.02, phase="v4_perception", **common)
    with pytest.raises(ValueError, match="unavailable"):
        ledger.reserve(amount=.01, phase="v4_editing", **{**common, "model": "gpt-6.2-sol"})

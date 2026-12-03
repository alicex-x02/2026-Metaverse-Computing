from pathlib import Path

import numpy as np
import pytest
from test_interior_hollowing import volume
from test_semantic_agent import synthetic_context

from scripts.generate_sam_prompts import prompt
from scripts.lift_automatic_sam import conflicting_types, fuse_votes
from src.agents.functional_agent import FunctionalAgent, PlanV2, Step
from src.agents.functional_tools import Command, EditPolicy, FunctionalEditor
from src.agents.grounding.candidate_regions import opening_candidates
from src.agents.grounding.geometry_provider import ground
from src.agents.grounding.identity import PerceptionV2, RegionAlignment, align
from src.agents.semantic_editing import Alignment
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import ROOT, read_yaml
from src.geometry.block_observation import BlockGeometry
from src.minecraft.interior import virtual_interior_mask


def policy():
    return EditPolicy.model_validate(read_yaml(ROOT / "configs/agents/v2/editing_policy.yml"))


def alignment(component="C001", region="WALL", semantic="wall", evidence=None, score=.61):
    return RegionAlignment(component_id=component, region_id=region, semantic_type=semantic,
                           evidence_ids=evidence if evidence is not None else ["S1", "front"],
                           confidence=score, reason="fixture reference and geometry")


def v2_fixture(tmp_path):
    ctx, regions, _, old, _ = synthetic_context(tmp_path)
    ctx.config.agent_version = "v2"
    ctx.config.semantic_agent = Path("configs/agents/v2/semantic_agent.yml")
    semantic = old.model_dump(mode="json")
    brief = {"status": "observed", "image_ids": ["S1"], "confidence": .9, "description": "Visible red masonry"}
    semantic["semantic_components"] = [
        {"semantic_type": kind, "display_name": name, "shape": "fixture", "apparent_material": material, "evidence": brief}
        for kind, name, material in (("wall", "main nave facade", "red brick"),
                                     ("wall", "tower-side wall", "red brick"),
                                     ("roof", "main nave roof", "gray slate"),
                                     ("window", "left window", "clear glazing"),
                                     ("window", "right window", "clear glazing"),
                                     ("door", "west entry", "wooden door"))
    ]
    for key in ("WALL", "ROOF", "WINDOW", "DOOR"):
        regions[key].geometry_metadata = {"views": ["front"], "frame_support": True}
    return ctx, regions, PerceptionV2.model_validate(semantic)


def test_material_execution_rollback_and_export(tmp_path):
    ctx, regions, semantic = v2_fixture(tmp_path)
    steps = [Step(stage="appearance", command=Command(tool="replace_region_material", region_id="WALL",
                                                      block_id=block)) for block in
             ("minecraft:white_concrete", "minecraft:bricks")]
    agent = FunctionalAgent(ctx, regions=regions, mock_perception=semantic,
                            demonstration=PlanV2(alignments=[alignment()], steps=steps))
    result = agent.run()
    coords = set(map(tuple, ctx.initial.coordinates))
    assert set(map(tuple, result.final.coordinates)) == coords
    assert result.actions[0]["result"]["reason_code"] == "unsupported_material"
    assert result.actions[1]["result"]["changed"] == 3
    assert result.actions[1]["result"]["component_id"] == "C001"
    assert result.actions[1]["result"]["occupancy_preserved"]
    assert result.final.to_mock_world().blocks[(8, 3, 4)] == "minecraft:bricks"
    assert (agent.output / "patch_01/comparison.png").is_file()
    agent.editor.rollback()
    assert agent.editor.blocks[(8, 3, 4)] == "minecraft:stone_bricks"


@pytest.mark.parametrize(("kwargs", "reason"), [
    ({"component": "bad"}, "unknown_component_id"), ({"region": "bad"}, "unknown_region_id"),
    ({"semantic": "roof"}, "semantic_type_mismatch"), ({"evidence": ["front"]}, "insufficient_evidence"),
    ({"score": .42}, "insufficient_confidence"),
])
def test_exact_id_and_evidence_rejection(tmp_path, kwargs, reason):
    ctx, regions, semantic = v2_fixture(tmp_path)
    agent = FunctionalAgent(ctx, regions=regions, mock_perception=semantic)
    from src.agents.grounding.identity import component_registry

    rows = align(regions, component_registry(semantic), [alignment(**kwargs)], {"S1"}, {"front"}, agent.editor.policy)
    assert rows[0]["reason_code"] == reason


def test_descriptive_v1_label_and_distinct_v2_id(tmp_path):
    _, regions, semantic = v2_fixture(tmp_path)
    v1 = Alignment(component="main nave roof", region_ids=["ROOF"], supporting_image_ids=["S1"],
                   confidence=.77, evidence="visible", status="inferred")
    assert ground(regions, [v1], {"S1"}, {"roof"})[0]["registration_status"] == "unresolved"
    from src.agents.grounding.identity import component_registry

    registry = component_registry(semantic)
    assert registry["C004"]["semantic_type"] == registry["C005"]["semantic_type"] == "window"
    assert registry["C004"]["display_name"] != registry["C005"]["display_name"]
    rows = align(regions, registry, [alignment(component="C003", region="ROOF", semantic="roof")],
                 {"S1"}, {"front"}, policy())
    assert rows[0]["state"] == "grounded"


def test_functional_risks_and_valid_states(tmp_path):
    ctx, regions, semantic = v2_fixture(tmp_path)
    from src.agents.grounding.identity import component_registry

    opts = read_yaml(ROOT / ctx.config.semantic_agent)
    editor = FunctionalEditor(ctx.initial, regions, policy(), opts["materials"], read_yaml(ROOT / opts["tools"]))
    args = (regions, component_registry(semantic))
    align(*args, [alignment("C004", "WINDOW", "window"), alignment("C006", "DOOR", "door", score=.75)],
          {"S1"}, {"front"}, editor.policy)
    door = Command(tool="place_door", region_id="DOOR", position=[7, 1, 4], facing="north", block_id="minecraft:oak_door")
    pane = Command(tool="replace_window_with_panes", region_id="WINDOW", block_id="minecraft:glass_pane")
    assert editor.call("functional", pane)["reason_code"] == "insufficient_confidence"
    assert editor.call("functional", door)["reason_code"] == "insufficient_confidence"
    align(*args, [alignment("C004", "WINDOW", "window", score=.84), alignment("C006", "DOOR", "door", score=.85)],
          {"S1"}, {"front"}, editor.policy)
    assert editor.call("functional", pane)["validation"]["valid_window_region_count"] == 1
    assert editor.call("functional", door)["validation"]["valid_door_count"] == 1


def test_multiscale_virtual_envelope_never_exports_gap_fill(tmp_path):
    data = volume("leak")
    virtual = virtual_interior_mask(data)
    assert virtual.envelope[4, 4, 1] and virtual.core[4, 4, 4]
    assert not virtual.removal[4, 4, 1]
    assert not (virtual.protected & virtual.removal).any()
    assert len(data.coordinates) == 217
    ctx, _, _ = v2_fixture(tmp_path)
    candidates = opening_candidates(ctx.initial, BlockGeometry(ctx.initial), ctx.palette, virtual_interior_mask(ctx.initial))
    assert any(p.kind == "window" and p.geometry_metadata["frame_support"] for p in candidates.values())


def test_auto_prompt_uses_visible_candidate_and_competitor():
    ids = np.zeros((40, 50), dtype=int)
    ids[10:30, 10:40] = 7
    ids[10:30, 40:43] = 8
    result = prompt(ids, np.array([7]), np.array([8]))
    assert result["box"] == [10, 10, 39, 29]
    assert {ids[y, x] for x, y, label in result["points"] if label} == {7}
    assert {ids[y, x] for x, y, label in result["points"] if not label} == {8}
    assert prompt(ids, np.array([9]), np.array([8])) is None


def test_mask_fusion_partial_visibility_and_conflicts():
    front = (None, np.array([True, True, False, True]), np.array([True, True, False, True]))
    back = (None, np.array([False, True, False, True]), np.array([False, False, False, True]))
    visible, positive, wall = fuse_votes([front, back])
    assert visible.tolist() == [1, 2, 0, 2]
    assert positive.tolist() == [1, 1, 0, 2]
    assert wall.tolist() == [True, False, False, True]
    conflict = conflicting_types({"wall": wall, "roof": np.array([False, True, False, True])}, 4)
    assert (wall & ~conflict).tolist() == [True, False, False, False]


def test_v2_budget_cannot_start_fresh_or_lose_v1_cost(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    data = {"operation": "planning", "model": "gpt-6-luna", "run": "unit"}
    with pytest.raises(ValueError, match="original persistent"):
        ledger.reserve(amount=.04, phase="v2_debug", **data)
    ledger.reserve(amount=.35, phase="debug", **data)
    ledger.reserve(amount=.12, phase="v2_debug", **data)
    with pytest.raises(ValueError, match="before any HTTP"):
        ledger.reserve(amount=.04, phase="v2_debug", **data)
    from src.experiments.artifacts import load_json

    summary = load_json(ledger.folder / "usage_summary.json")
    assert summary["accounted_usd"] == .47
    assert summary["unknown_or_in_progress_pairs"] == 2

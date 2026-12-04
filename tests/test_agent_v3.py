from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from src.agents.component_editor import ComponentEditor, ComponentPolicy
from src.agents.functional_tools import Patch
from src.agents.global_agent import Goal
from src.agents.grounding.component_assembly import Assembly
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger


@dataclass
class EditorFixture:
    initial: dict
    blocks: dict
    regions: dict
    data: object
    policy: object
    materials: dict


def scene():
    walls = {(x, y, z) for x in range(2, 9) for y in range(2, 6) for z in (2, 6)}
    roof = {(x, 6, z) for x in range(2, 9) for z in range(2, 7)}
    tower = {(2, 9, 2), (2, 10, 2), (2, 11, 2)}
    opening = (5, 3, 2)
    trim = (7, 2, 2)
    agreement = (8, 5, 2)
    deliberate_conflict = (7, 5, 2)
    states = dict.fromkeys(walls | roof | tower, "minecraft:smooth_stone")
    states[opening] = "minecraft:glass"
    states[trim] = "minecraft:stone_bricks"
    p1 = {p for p in walls if p[2] == 2}
    p2 = walls - p1
    patches = {"R1": Patch(p1, "wall"), "R2": Patch(p2, "wall"),
               "R3": Patch({p for p in roof if p[0] < 6} | {deliberate_conflict}, "roof"),
               "R4": Patch({p for p in roof if p[0] >= 6}, "roof"),
               "W1": Patch({opening}, "window"), "F1": Patch({(3, 2, 2)}, "foundation"),
               "S1": Patch({agreement}, "wall", registered_mask={"geometry_candidate_id": "R1",
                                                                 "views": ["front"], "multi_view_supported_voxels": 0})}
    editor = EditorFixture(states, states.copy(), patches, SimpleNamespace(dimensions=(13, 13, 10)),
                           SimpleNamespace(material_evidence={"minecraft:bricks": ["brick"],
                                                              "minecraft:polished_andesite": ["gray"]}),
                           {"wall": ["minecraft:bricks"], "roof": ["minecraft:polished_andesite"]})
    return editor, opening, trim, agreement, deliberate_conflict


def goal(cid, semantic_type, scope, target):
    return Goal(component_id=cid, semantic_type=semantic_type, operation="replace_component_material",
                region_scope=scope, target_material=target, preserve_openings=True, preserve_geometry=True,
                confidence=.79, evidence_ids=["S1"], reason="shared states and observed material")


def test_global_batch_multiple_surfaces_exact_masks_and_independent_rollback():
    ed, opening, trim, agreement, conflict = scene()
    assembly = Assembly(ed)
    assert assembly.groups["main_wall"].geometry.keys() >= {"R1", "R2"}
    assert assembly.groups["main_roof"].geometry.keys() >= {"R3", "R4"}
    assert conflict in assembly.conflicting
    assert opening in assembly.protected_openings
    assert assembly.inspect("get_sam_geometry_overlap", "S1")["source_overlap_voxels"] == 1
    assert assembly.inspect("list_sam_regions", "")["S1"]["source_overlap_voxels"] == 1
    policy = ComponentPolicy(max_per_component=100, max_material_total=180, min_grounding=.58,
                             replaceable_sources={"wall": ["minecraft:smooth_stone"], "roof": ["minecraft:smooth_stone"]})
    batch = ComponentEditor(ed, assembly, policy)
    components = {"C001": {"semantic_type": "wall", "evidence": {"status": "observed"}, "evidence_ids": ["S1"],
                           "apparent_material": "red brick"},
                  "C002": {"semantic_type": "roof", "evidence": {"status": "observed"}, "evidence_ids": ["S1"],
                           "apparent_material": "cool gray"}}
    roof = goal("C002", "roof", "main_roof", "minecraft:polished_andesite")
    wall = goal("C001", "wall", "main_wall", "minecraft:bricks")
    rejected = batch.process(wall.model_copy(update={"target_material": "minecraft:stone_bricks"}), components, {"S1"})
    assert rejected["reason_code"] == "unsupported_target_material"
    revised = wall.model_copy(update={"evidence_ids": ["S1", "front", "isometric"]})
    wrong_view = wall.model_copy(update={"evidence_ids": ["S1", "fabricated_view"]})
    invalid = batch.process(wrong_view, components, {"S1"}, view_ids={"front", "isometric"})
    assert invalid["reason_code"] == "unsupported_reference"
    first = batch.process(revised, components, {"S1"}, view_ids={"front", "isometric"})
    second = batch.process(roof, components, {"S1"})
    assert first["changed"] > 20 and second["changed"] > 20
    assert ed.initial.keys() == ed.blocks.keys()
    assert ed.blocks[opening] == ed.initial[opening] and ed.blocks[trim] == ed.initial[trim]
    assert ed.blocks[conflict] == ed.initial[conflict]
    assert batch.voxel_provenance[agreement]["basis"] == "geometry_sam_agreement"
    assert batch.rollback("C001")
    assert all(ed.blocks[tuple(p)] == ed.initial[tuple(p)] for p in first["change_mask"])
    assert all(ed.blocks[tuple(p)] == "minecraft:polished_andesite" for p in second["change_mask"])


def test_v3_budget_requires_cumulative_history_and_disallows_sol(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    args = {"operation": "perception", "run": "test"}
    with pytest.raises(ValueError, match="V2 history"):
        ledger.reserve(amount=.04, phase="v3_development", model="gpt-6-luna", **args)
    ledger.reserve(amount=.1, phase="debug", model="gpt-6-luna", **args)
    ledger.reserve(amount=.08, phase="v2_debug", model="gpt-6-luna", **args)
    with pytest.raises(ValueError, match="unavailable"):
        ledger.reserve(amount=.04, phase="v3_terra", model="gpt-6.2-sol", **args)
    with pytest.raises(ValueError, match="unavailable"):
        ledger.reserve(amount=.04, phase="v3_development", model="gpt-6.1-terra", **args)
    ledger.reserve(amount=.06, phase="v3_development", model="gpt-6-luna", **args)
    with pytest.raises(ValueError, match="before any HTTP"):
        ledger.reserve(amount=.05, phase="v3_development", model="gpt-6-luna", **args)

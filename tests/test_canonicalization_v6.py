import numpy as np
import pytest

from src.agents.canonicalization_agent_v6 import (
    no_more_progress,
    protect_domains,
    publish,
    trial,
)
from src.agents.grounding.canonicalization_v6 import (
    Domains,
    array_mask,
    component_metrics,
    global_semantic_mask_completion,
    local_states,
    replace_materials,
    validate_change,
)
from src.agents.material_registry_v6 import MaterialPlan, validate_plan
from src.agents.refinement_v5 import checkpoint_stage, restore
from src.minecraft.block_data import BlockData


@pytest.fixture
def noisy_surfaces():
    size = (9, 9, 3)
    positions = {
        "main_wall": {(x, 3, 0) for x in range(3, 8)} | {(x, 4, 0) for x in range(3, 8)},
        "main_roof": {(x, 5, z) for x in range(3, 8) for z in (0, 1)},
        "raised_wall": {(2, y, 0) for y in range(3, 7)},
        "raised_roof": {(2, y, 0) for y in range(7, 9)},
        "foundation": {(x, 2, 0) for x in range(2, 8)},
    }
    protected = {(3, 3, 0), (7, 5, 1), (2, 6, 0)}
    choices = {role: "minecraft:bricks" if "wall" in role else "minecraft:polished_andesite" for role in positions}
    choices["foundation"] = None
    palette = ("minecraft:cyan_terracotta", "minecraft:stone", "minecraft:oak_door[half=lower]", "minecraft:invalid_fixture",
               "minecraft:glass_pane")
    coords = sorted(set.union(*positions.values()))
    stateful = {(3, 3, 0): 2, (7, 5, 1): 3, (2, 6, 0): 4}
    data = BlockData(np.asarray(coords), np.asarray([stateful.get(p, i % 2) for i, p in enumerate(coords)]),
                     palette, size, (5, 12, -8))
    domains = Domains({key: array_mask(size, {min(claim - protected)}) for key, claim in positions.items()},
                      {key: array_mask(size, claim - protected) for key, claim in positions.items()},
                      {"verified_opening_and_unknown": array_mask(size, protected)}, array_mask(size, coords),
                      array_mask(size, coords), array_mask(size, set()), array_mask(size, set()))
    return data, domains, choices


def test_complete_noisy_connected_components_and_freeze_foundation(noisy_surfaces):
    data, domains, choices = noisy_surfaces
    protect_domains(domains, choices)
    prior = {key: np.zeros(data.dimensions, bool) for key in domains.seed}
    masks, _ = global_semantic_mask_completion(domains, prior, {}, {}, 6, 6)
    protect = np.logical_or.reduce(list(domains.protected.values()))
    pre, _ = component_metrics(data, data, domains, masks, choices, .9)
    assert pre["main_roof"]["residual"] > 1
    changed, edits = replace_materials(data, masks, choices, protect)
    assert np.array_equal(data.coordinates, changed.coordinates)
    assert data.offset == changed.offset
    assert len(edits) == sum(int(p.sum()) for p in masks.values())
    before, after = local_states(data), local_states(changed)
    assert all(before[p] == after[p] for p in before if protect[p])
    assert after[(3, 4, 0)] == "minecraft:bricks"
    assert after[(3, 5, 0)] == "minecraft:polished_andesite"
    assert after[(2, 5, 0)] == "minecraft:bricks"
    assert after[(2, 7, 0)] == "minecraft:polished_andesite"
    metrics, _ = component_metrics(data, changed, domains, masks, choices, .9)
    assert all(row["consistency"] == 1 for key, row in metrics.items() if key != "foundation")
    assert metrics["foundation"]["status"] == "deferred"


def test_conflict_or_protection_rolls_back(noisy_surfaces):
    data, domains, choices = noisy_surfaces
    protected = np.logical_or.reduce(list(domains.protected.values()))
    previous = {key: np.zeros_like(protected) for key in domains.seed}
    point = (4, 4, 0)
    collision = array_mask(protected.shape, {point})
    result, edits, retained, status, failure = trial(data, {**previous, "main_wall": collision, "main_roof": collision},
                                                      choices, protected, previous, 2)
    assert result is data and not edits and retained is previous and status == "rolled_back"
    assert "conflicting" in failure["reason"]
    with pytest.raises(ValueError, match="occupied coordinates"):
        incomplete = BlockData(data.coordinates[1:], data.palette_indices[1:], data.palette, data.dimensions, data.offset)
        validate_change(data, incomplete, {})


def test_seed_distance_stops_even_with_sam_votes(noisy_surfaces):
    _, domains, _ = noisy_surfaces
    role = "main_wall"
    masks, additions = global_semantic_mask_completion(domains, domains.seed, {}, {role: domains.eligible[role]}, 1, 2)
    assert masks[role][(5, 3, 0)]
    assert additions[role].any()
    assert not masks[role][(7, 3, 0)]


def test_checkpoint_and_early_stopping(tmp_path):
    data = BlockData(np.asarray([[0, 0, 0]]), np.asarray([0]), ("minecraft:bricks",), (2, 2, 2))
    identity = {"registry": "immutable"}
    folder, stage = checkpoint_stage(tmp_path, 0)
    opts = {"early_stopping": True, "patience": 2}
    memory = {"no_progress": 1}
    assert not no_more_progress(memory, opts)
    memory["no_progress"] += 1
    assert no_more_progress(memory, opts)
    publish(stage, folder, data, memory, {"status": "initial", "identity": identity})
    restored, recalled, _ = restore(folder, identity)
    assert local_states(restored) == local_states(data) and recalled == memory


def test_canonical_plan_rejects_unknown_glass_or_conflicting_ids():
    entries = {"main_roof": {"id": "R", "semantic_type": "roof", "appearance": {
        "observed_color": "blue gray", "material_family": "stone_masonry"}, "evidence_ids": ["reference_01"]}}
    base = {"role": "main_roof", "component_id": "R", "confidence": "high", "evidence": "visible surface"}
    palette = {"minecraft:polished_andesite": [100, 100, 100]}
    for material in ("minecraft:glass", "minecraft:invalid_fixture"):
        with pytest.raises(ValueError, match="palette"):
            validate_plan(MaterialPlan(components=[{**base, "canonical_block": material}]), entries, palette)
    plan = MaterialPlan(components=[{**base, "canonical_block": "minecraft:polished_andesite"}])
    assert validate_plan(plan, entries, palette)["main_roof"]["canonical_block"] == "minecraft:polished_andesite"
    with pytest.raises(ValueError, match="exactly once"):
        validate_plan(MaterialPlan(components=plan.components * 2), entries, palette)

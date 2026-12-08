from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.run_agent_v61 import CONFIG, loaded
from src.agents.canonicalization_agent_v61 import refine, support_masks
from src.agents.grounding.canonicalization_v6 import Domains, array_mask
from src.agents.grounding.steep_roof_v61 import audit_old, estimate_onset, infer
from src.agents.roof_hierarchy_v61 import ROLES, inherited_materials
from src.experiments.registry import read_yaml
from src.minecraft.block_data import BlockData

OPTIONS = {"onset_area_ratio": .84, "max_roof_distance": 36, "wave_steps": 4,
           "seed_distance_fraction": 1., "min_view_angles": 2}


def test_roof_hierarchy_and_inheritance():
    assert ROLES["raised_roof"] == ("building.roof.steep_roof.spire_roof", "steep")
    assert ROLES["main_roof"][1] == "conventional"
    original = {"main_wall": "bricks", "main_roof": "white", "raised_roof": "andesite"}
    assert inherited_materials(original, "shared") == {"main_wall": "bricks", "main_roof": "shared", "raised_roof": "shared"}
    assert inherited_materials(original, "shared", {"raised_roof": "child"})["raised_roof"] == "child"
    with pytest.raises(ValueError):
        inherited_materials(original, "shared", {"main_wall": "invalid"})


def test_nonmonotonic_cross_section():
    area = np.array([100]*8 + [81, 74, 88, 61, 50, 37, 20, 14, 4, 2])
    onset = estimate_onset(area, [7, 8, 8, 9, 11, 13], .84)
    assert 8 <= onset <= 11
    assert estimate_onset(np.array([100]*12), [4]*10, .84) is None


def test_taper_classifies_side_faces_and_preserves_vertical_walls():
    shape = (15, 23, 15)
    occupied = np.zeros(shape, bool)
    for y in range(18):
        radius = max(1, 5 - max(0, y-7)//2)
        occupied[7-radius:8+radius, y, 7-radius:8+radius] = True
    occupied[7, 18:22, 7] = True
    coords = np.argwhere(occupied)
    data = BlockData(coords, np.zeros(len(coords), dtype=np.int32), ("minecraft:stone",), shape)
    seeds = {"raised_roof": array_mask(shape, {(3, 10, 7), (4, 12, 7), (7, 14, 5), (9, 14, 7)}),
             "raised_wall": array_mask(shape, {(2, 5, 7), (12, 5, 7), (7, 5, 2), (7, 5, 12)})}
    domains = Domains(seeds, {"raised_roof": seeds["raised_roof"]}, {"base": array_mask(shape, {(7, 21, 7)})},
                      occupied, occupied, np.zeros(shape, bool), np.zeros(shape, bool))
    # Dense tower wall seed silhouettes support footprint inference.
    domains.seed["raised_wall"] |= occupied & (np.indices(shape)[1] == 5)
    roof = infer(data, domains, OPTIONS)
    assert roof.onset and 8 <= roof.onset <= 13
    assert np.any(roof.slope & roof.candidate)
    assert not roof.candidate[2, 5, 7]
    assert roof.apex[7, 21, 7] and not roof.candidate[7, 21, 7]


def test_view_corroboration_required_for_reassigned_wall():
    shape = (5, 5, 5)
    candidate = array_mask(shape, {(1, 1, 1), (2, 1, 1), (3, 1, 1)})
    seed = array_mask(shape, {(1, 1, 1)})
    old = {"raised_wall": array_mask(shape, {(2, 1, 1)}), "raised_roof": seed}
    roof = SimpleNamespace(candidate=candidate, seed=seed, wall=np.zeros(shape, bool), limit=6)
    views = {"2,1,1": ["front"], "3,1,1": ["right"]}
    one = refine({k: v.copy() for k, v in old.items()}, roof, np.zeros(shape, bool), views, old, 2, OPTIONS)
    assert one["raised_wall"][2, 1, 1] and one["raised_roof"][3, 1, 1]
    views["2,1,1"].append("right")
    assert support_masks(views, shape, 2)[1][2, 1, 1]
    two = refine({k: v.copy() for k, v in old.items()}, roof, np.zeros(shape, bool), views, old, 2, OPTIONS)
    assert two["raised_roof"][2, 1, 1] and not two["raised_wall"][2, 1, 1]


def test_seem_historical_domain_and_real_candidate_audit():
    if not Path("outputs/reports/agent-v6/run_index.json").is_file():
        pytest.skip("Archived local experiment data unavailable.")
    source, _, old, frozen, domains, roof = loaded(read_yaml(CONFIG))
    audit = audit_old(domains, old, roof)
    assert len(source.data.coordinates) == 7972
    assert sum(int(mask.sum()) for mask in frozen.values()) == 5956
    assert audit["old_candidate"] == 276 and audit["old_unassigned"] == 47
    assert len(audit["old_missing_seed_disconnected"]) == 47
    assert not audit["old_missing_distance_only"] and roof.onset is not None
    assert audit["revised_only"] and audit["revised_over_historical_wall"]

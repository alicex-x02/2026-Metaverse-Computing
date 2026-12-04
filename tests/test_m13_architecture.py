from pathlib import PurePosixPath

import pytest

from scripts.prepare_architecture_3dgs import allowed_relative, lod_files
from src.experiments.artifacts import load_json, object_hash
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger


def test_authorization_migrates_without_reset_or_repetition(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    common = {"operation": "perception", "run": "fixture", "model": "gpt-6-luna"}
    with pytest.raises(ValueError, match="V3 history"):
        ledger.apply_m13_authorization()
    ledger.reserve(amount=.08, phase="debug", **common)
    ledger.reserve(amount=.07, phase="v2_debug", **common)
    ledger.reserve(amount=.02, phase="v3_development", **common)
    prior = object_hash(load_json(ledger.path)["requests"])
    caps = ledger.apply_m13_authorization()
    assert caps["authorized_ceiling_usd"] == 6.0
    assert caps["working_remaining_usd"] == 5.63
    assert ledger.apply_m13_authorization() == caps
    data = load_json(ledger.path)
    assert object_hash(data["requests"]) == prior
    assert len(data["authorization_changes"]) == 1
    ledger.reserve(amount=.23, phase="m13_luna", **common)
    with pytest.raises(ValueError, match="before any HTTP"):
        ledger.reserve(amount=.08, phase="m13_luna", **common)


def test_lod_traversal_keeps_only_finest_of_selected_public_scene():
    node = {"children": [{"lods": {"0": {"file": 2, "count": 15}, "1": {"file": 1, "count": 8}}},
                         {"lods": {"1": {"file": 1, "count": 3}}},
                         {"lods": {"0": {"file": 0, "count": 6}}}]}
    assert list(lod_files(node)) == [(2, 15), (0, 6)]
    assert allowed_relative("0_1/meta.json") == PurePosixPath("0_1/meta.json")
    with pytest.raises(ValueError):
        allowed_relative("../meta.json")

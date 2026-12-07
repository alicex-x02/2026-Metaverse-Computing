"""Exercise the spending guard with a disposable ledger and no API traffic."""

import pytest

from src.experiments.artifacts import load_json, write_json
from src.experiments.budget import ASTRA, PILOT_CAMPAIGN, BudgetLedger


def test_astra_phase_budget_rechecks_measured_request_and_preserves_history(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    ledger.folder.mkdir()
    historical = {"id": "historical", "phase": "v5_pair", "accounted_usd": 1.05, "status": "settled"}
    write_json(ledger.path, {"authorized_ceiling_usd": 6, "target_ceiling_usd": 5.8, "requests": [historical]})

    def reserve(amount, phase="m16_boxes", model=ASTRA):
        return ledger.reserve(amount=amount, phase=phase, operation="localization", model=model, run="test")

    with pytest.raises(ValueError, match="exclusive"):
        reserve(.1, "v5_pair")
    with pytest.raises(ValueError, match="exclusive"):
        reserve(.1, model="gpt-6-luna")
    first = reserve(.154)
    ledger.resize_m16(first, .29)
    ledger.settle(first, amount=.29, generation=.2, rows=[])
    second = reserve(.154)
    with pytest.raises(ValueError, match="before generation"):
        ledger.resize_m16(second, .27)
    data = load_json(ledger.path)
    assert data["requests"][0] == historical
    assert data["requests"][2]["reserved_usd"] == .154
    alternate = reserve(.154, "m16_sam")
    ledger.resize_m16(alternate, .27)
    assert BudgetLedger.summary(load_json(ledger.path))["by_phase"]["m16_sam"] == .27

import pytest
from pydantic import ValidationError

from scripts.m22_late import material_plan_schema
from src.experiments.artifacts import write_json
from src.experiments.budget import (
    M21_PHASE,
    M22_PHASE,
    M22_RECOVERY,
    PILOT_CAMPAIGN,
    BudgetLedger,
)


def test_recovery_guard_and_single_attempt(tmp_path):
    ledger = BudgetLedger(tmp_path/PILOT_CAMPAIGN)
    ledger.folder.mkdir()
    write_json(ledger.path, {'authorized_ceiling_usd': 6, 'target_ceiling_usd': 5.8, 'requests': [
        {'id': phase, 'phase': phase, 'status':'settled', 'accounted_usd': .01} for phase in (M21_PHASE,M22_PHASE)]})
    args = {'phase':M22_RECOVERY, 'operation':'perception', 'run':'recovery', 'model':'gpt-6-luna'}
    with pytest.raises(ValueError, match='blocked'):
        ledger.reserve(amount=.051, **args)
    token = ledger.reserve(amount=.01, **args)
    ledger.settle(token, amount=.01, generation=.005, rows=[])
    with pytest.raises(ValueError, match='already been recorded'):
        ledger.reserve(amount=.01, **args)


def test_recovery_schema_rejects_deferred_groups():
    decision = {'group':'foundation', 'block':'minecraft:calcite', 'ranking':['minecraft:calcite'],
                'color_evidence':'observed', 'texture_evidence':'observed', 'suitability':'wall',
                'confidence':'medium', 'changes_historical':True, 'reason':'sample'}
    with pytest.raises(ValidationError):
        material_plan_schema(('main_wall', 'raised_wall')).model_validate({'selections':[decision]})

import numpy as np
import pytest

from scripts.deploy_m22 import poses
from scripts.m22_late import SceneMaterialPlan, material_plan_schema, photo_samples
from src.agents.frozen_material_agent_v62 import validate_plan
from src.agents.roof_hierarchy_v61 import registry
from src.experiments.artifacts import write_json
from src.experiments.budget import M21_PHASE, M22_PHASE, PILOT_CAMPAIGN, BudgetLedger


def test_m22_uses_existing_luna_budget_without_overwriting_prior_history(tmp_path):
    ledger = BudgetLedger(tmp_path / PILOT_CAMPAIGN)
    ledger.folder.mkdir()
    write_json(ledger.path, {'authorized_ceiling_usd': 6, 'target_ceiling_usd': 5.8,
                             'requests': [{'phase': M21_PHASE, 'status': 'settled', 'accounted_usd': .02}]})
    with pytest.raises(ValueError, match='requires Luna'):
        ledger.reserve(amount=.01, phase=M22_PHASE, operation='test', model='gpt-6.2-sol', run='test')
    with pytest.raises(ValueError, match='blocked'):
        ledger.reserve(amount=1.01, phase=M22_PHASE, operation='test', model='gpt-6-luna', run='test')
    assert ledger.reserve(amount=.01, phase=M22_PHASE, operation='test', model='gpt-6-luna', run='test')


def test_m22_photo_annotations_are_in_image_space_and_do_not_force_wall_or_spire():
    house, descriptions = photo_samples('exterior-capture-house')
    assert house.keys() == descriptions.keys() == {'main_roof'}
    assert all(0 <= coord < 750 for corners in house.values() for point in corners for coord in point)
    assert 'raised_roof' in photo_samples('spandet-kirke')[0]


def test_scene_material_choices_allow_optional_groups_and_reject_unknown_ids():
    block = 'minecraft:terracotta'
    selection = {'group': 'main_roof', 'block': block, 'ranking': [block], 'color_evidence': 'warm',
                 'texture_evidence': 'matte', 'suitability': 'roof', 'confidence': 'medium',
                 'changes_historical': True, 'reason': 'closest surface'}
    tables = {'main_roof': {'shortlist': [{'block': block, 'eligible': True}]}}
    options = {'groups': {'main_roof': ['main_roof']}}
    historical = {'main_roof': None}
    assert validate_plan(SceneMaterialPlan(selections=[selection]), tables, historical, options) == {'main_roof': block}
    assert material_plan_schema(tables).model_validate({'selections': [selection]}).selections[0].group == 'main_roof'
    with pytest.raises(ValueError, match='unknown material group'):
        validate_plan(SceneMaterialPlan(selections=[{**selection, 'group': 'tower'}]), tables, historical, options)


def test_absent_roof_hierarchy_role_stays_absent_and_video_pose_outside():
    from types import SimpleNamespace

    source = SimpleNamespace(entries={}, semantics={}, generic_hierarchy=True)
    assert registry(source, {}, {}, {}, {}, 'full', {}) == {}
    _, details = poses({'ground_y': 0, 'bounds_xz': [[0, 0], [64, 64]],
                        'slots': [{'origin': [5, 0, 5], 'size': [64, 32, 25], 'condition': 'baseline',
                                   'methods': ['baseline']}]})
    shot = details['baseline']
    assert shot['pose'][1] > shot['bounds'][1][1]
    assert np.isfinite(shot['pose']).all()

def test_late_distinct_payload_gets_new_pad_without_rewriting_saved_gallery(tmp_path, monkeypatch):
    from scripts import deploy_m22

    monkeypatch.setattr(deploy_m22, 'GALLERY', tmp_path)
    monkeypatch.setattr(deploy_m22, 'SCENES', ('spandet-kirke',))
    saved = tmp_path/'spandet-kirke-gallery-0'
    saved.mkdir()
    write_json(saved/'deployment_manifest.json', {'bounds_xz': [[650,-4], [716,32]],
        'slots': [{'condition': 'baseline', 'source_sha256': 'base'}]})
    catalog = {'baseline': {'source_sha256': 'base', 'methods': ['baseline']},
               'v6': {'source_sha256': 'late', 'methods': ['v6']}}
    monkeypatch.setattr(deploy_m22, 'candidates', lambda scene, matrix: catalog)

    def new_pad(config, verified_catalog):
        [condition] = config['rows'][0]
        x, z = config['origin']
        return {'bounds_xz': [[x-5,z-4],[x+64,z+32]],
                'slots': [{'condition': condition, 'source_sha256': verified_catalog[condition]['source_sha256']}]}

    monkeypatch.setattr(deploy_m22, 'layout', new_pad)
    pending = list(deploy_m22.layouts([], [{'bounds_xz': [[0,0], [526,137]]}]))
    assert [key for key, _ in pending] == ['spandet-kirke-gallery-0', 'spandet-kirke-gallery-1']
    assert pending[0][1]['slots'][0]['source_sha256'] == 'base'
    assert pending[1][1]['slots'][0]['source_sha256'] == 'late'

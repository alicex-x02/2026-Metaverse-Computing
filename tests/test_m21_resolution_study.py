import numpy as np
import pytest

from scripts.deploy_m21 import disjoint, plan_gallery
from scripts.study_m21_geometry import common_cells
from src.agents.grounding.canonicalization_v6 import Domains
from src.agents.grounding.steep_roof_v61 import infer
from src.experiments.artifacts import write_json
from src.experiments.budget import M19_PHASE, M21_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.geometry.spatial_scale import NATIVE_SCALE, SpatialScale
from src.minecraft.block_data import BlockData, write_schematic


def one_block(shape, coordinates=((0, 0, 0),)):
    return BlockData(np.array(coordinates, dtype=np.int32), np.zeros(len(coordinates), dtype=np.int32),
                     ('minecraft:stone',), shape, (0, 0, 0))


def test_resolution_scale_preserves_legacy_lengths_and_kernel():
    assert (NATIVE_SCALE.distance(3), NATIVE_SCALE.area(7), NATIVE_SCALE.kernel(3)) == (3, 7, 3)
    assert (SpatialScale(2).distance(3), SpatialScale(2).area(7), SpatialScale(2).kernel(3)) == (6, 28, 5)


def test_common_grid_maps_voxel_centers_in_shared_frame():
    data = one_block((4, 4, 4), ((0, 0, 0), (1, 0, 0), (3, 2, 3)))
    tx = {'grid_to_raw': np.diag([.5, -.5, -.5, 1]).tolist()}
    ref = {'raw_to_grid': np.diag([1, -1, -1, 1]).tolist(), 'dimensions': (2, 2, 2)}
    assert np.argwhere(common_cells(data, tx, ref)).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_sparse_roof_preserves_domain_when_taper_onset_is_unresolved():
    data = one_block((2, 2, 2))
    empty = np.zeros(data.dimensions, dtype=bool)
    seed = empty.copy()
    seed[0, 0, 0] = True
    domain = Domains({'raised_roof': seed, 'raised_wall': empty}, {'raised_roof': seed},
                     {'detail': empty}, seed, seed, empty, empty)
    roof = infer(data, domain, {'wave_steps': 10, 'onset_area_ratio': .84, 'pitch_ratio': 2})
    assert roof.onset is None and roof.sides == {} and roof.limit == 10
    assert np.array_equal(roof.candidate, seed) and not roof.surrounded.any()


def test_m21_gallery_is_disjoint_from_m20_and_accounts_for_both_resolutions(tmp_path):
    previous = {'bounds_xz': [[-5, -26], [173, 430]]}
    sources = {}
    for role in ('baseline', 'v62'):
        for res in (64,128):
            root = tmp_path/f'{role}-r{res}'
            root.mkdir()
            data = one_block((res, 2, res//2), ((0, 0, 0), (res-1, 1, res//2-1)))
            data.save_npz(root/'block_data.npz')
            write_schematic(data, root/'building.schem')
            sources[root.name] = root
    result = plan_gallery(previous, sources)
    assert disjoint(previous['bounds_xz'], result['bounds_xz'], 64)
    assert [s['resolution'] for s in result['slots']] == [64,128,64,128]
    assert result['slots'][1]['xz'][0] - result['slots'][0]['xz'][0] >= 64+36
    assert result['slots'][2]['xz'][1] - result['slots'][0]['xz'][1] >= 64+36


def test_m21_ledger_requires_luna_and_enforces_phase_cap(tmp_path):
    ledger = BudgetLedger(tmp_path/PILOT_CAMPAIGN)
    ledger.folder.mkdir()
    write_json(ledger.path, {'authorized_ceiling_usd': 6, 'target_ceiling_usd': 5.8, 'requests': [
        {'phase': M19_PHASE, 'status': 'settled', 'accounted_usd': .01}]})
    with pytest.raises(ValueError, match='requires Luna'):
        ledger.reserve(amount=.01, phase=M21_PHASE, operation='test', model='gpt-6.2-sol', run='test')
    with pytest.raises(ValueError, match='blocked'):
        ledger.reserve(amount=.201, phase=M21_PHASE, operation='test', model='gpt-6-luna', run='test')
    assert ledger.reserve(amount=.01, phase=M21_PHASE, operation='test', model='gpt-6-luna', run='test')

"""Run the frozen V6, V6.1 and V6.2 stages on validated registered R128 Boxes."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts.study_m21_geometry import BASE, REPORT, checked
from src.agents.canonicalization_agent_v6 import run as run_v6
from src.agents.canonicalization_agent_v61 import read_masks
from src.agents.canonicalization_agent_v61 import run as run_v61
from src.agents.frozen_material_agent_v62 import FILES, loaded, run, select
from src.agents.grounding.canonicalization_v6 import build_domains
from src.agents.grounding.steep_roof_v61 import infer
from src.agents.material_registry_v6 import CONFIG, role_entries
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.registry import read_yaml
from src.geometry.spatial_scale import SpatialScale


def scaled(opts, ratio, fields):
    scale = SpatialScale(ratio)
    return {**opts, **{key: scale.distance(opts[key]) for key in fields}}


def seed_source(boxes, provenance):
    inputs = load_json(boxes/'run_config.json')
    final = load_json(boxes/'final_checkpoint.json')
    chain = resume_chain(Path(final['path']), final['identity'])
    archive = provenance['archive']['128']
    digest = archive['hashes']['block_data.npz']
    identity = final['identity']
    if (identity['initial_sha256'], identity['model'], identity['references'], inputs['resolution']) != (
            digest, 'gpt-6-luna', [provenance['reference_sha256']], 128):
        raise ValueError('The seed trajectory did not run against the verified R128 immutable observations.')
    if len(chain) < 2:
        raise ValueError('The Luna Boxes trajectory has no validated registered observations.')
    seed = Path(chain[1]['path'])
    semantics = load_json(seed/'component_registry.json')
    baseline = BASE/'resolution_128/block_data.npz'
    opts = read_yaml(CONFIG)
    ratio = provenance['archive']['64']['transform']['voxel_pitch']/archive['transform']['voxel_pitch']
    opts = scaled(opts, ratio, ('wave_steps', 'max_seed_steps'))
    opts.update(resolution=128, baseline=str(baseline), baseline_sha256=digest)
    path = REPORT/'manifests/v6_128_policy.json'
    write_json(path, opts)
    return SimpleNamespace(opts=opts, config=path, seed=seed, data=checked(baseline.parent), baseline=baseline,
                           reference=Path(opts['reference']), semantics=semantics, entries=role_entries(semantics),
                           render_palette=archive['palette']['rgb'], pitch_ratio=ratio), chain


def frozen_source(parent, source):
    best = load_json(parent/'best_checkpoint.json')
    last = load_json(parent/'final_checkpoint.json')
    resume_chain(Path(last['path']), last['identity'])
    if sha256_file(parent/'block_data.npz') != best['output_sha256']:
        raise ValueError('R128 V6.1 export differs from the selected checkpoint.')
    data = checked(parent)
    masks = read_masks(parent/'revised_component_masks.npz')
    excluded = np.logical_or.reduce([*read_masks(parent/'protected_masks.npz').values(),
                                     *read_masks(parent/'unresolved_voxels.npz').values()])
    if not np.array_equal(data.coordinates, source.data.coordinates):
        raise ValueError('V6.1 updated occupied geometry.')
    return SimpleNamespace(root=parent, hashes={name: sha256_file(parent/name) for name in (*FILES,'block_data.npz')},
                           reference=source.reference, masks=masks, excluded=excluded, data=data, resolution=128,
                           scene=source.opts['scene'], experiment='m21', input_manifest=load_json(parent/'input_manifest.json'),
                           historical=load_json(parent/'canonical_material_registry.json')['components'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boxes', required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    provenance = load_json(REPORT/'input_provenance.json')
    archived = loaded()
    source, chain = seed_source(args.boxes, provenance)
    v6_registry = Path('outputs/reports/agent-v6/shared/canonical_material_registry.json')
    v61_shared = Path('outputs/reports/agent-v6-1/shared')
    v62_shared = Path('outputs/reports/agent-v6-2/shared')
    registry = load_json(v6_registry)
    historical = load_json(v61_shared/'canonical_material_registry.json')
    material = load_json(v62_shared/'reference_appearance.json')
    palette = load_json(v62_shared/'source_palette_manifest.json')
    if (sha256_file(source.reference) != material['reference_sha256']
            or any(sha256_file(v62_shared/name) != digest for name,digest in palette['artifact_hashes'].items())
            or historical['reference_sha256'] != provenance['reference_sha256']
            or registry['identity']['cached_perception_sha256'] != object_hash(source.semantics)):
        raise ValueError('The cached model and palette evidence changed.')
    opts = read_yaml(Path('configs/agents/v6_2/materials.yml'))
    rankings = load_json(v62_shared/'candidate_rankings.json')
    if not (v62_shared/'material_selection_response.json').is_file():
        raise ValueError('M-21 requires the cached material decision.')
    choices, decision = select(archived, v62_shared, rankings, material['components'], opts)
    output = REPORT/'agent_v62_r128'
    state = output/'stage_index.json'
    stages = load_json(state) if state.is_file() else {'boxes': str(args.boxes.resolve())}
    if stages['boxes'] != str(args.boxes.resolve()):
        raise ValueError('An existing M-21 run uses a different Boxes trajectory.')
    if 'v6' not in stages:
        v6 = run_v6(source, registry, v6_registry, output/'v6', 'boxes')
        stages['v6'] = str(v6)
        write_json(state, stages)
    v6 = Path(stages['v6'])
    domains = build_domains(source)
    masks = read_masks(v6/'completed_component_masks.npz')
    frozen = read_masks(v6/'frozen_evaluation_masks.npz')
    roof_opts = scaled(read_yaml(Path('configs/agents/v6_1/roof.yml')), source.pitch_ratio,
                       ('wave_steps', 'max_roof_distance'))
    roof_opts['pitch_ratio'] = source.pitch_ratio
    if 'v61' not in stages:
        roof = infer(source.data, domains, roof_opts)
        v61 = run_v61(source, roof_opts, roof, domains, v6, masks, frozen, v61_shared, historical['components'],
                      'full', output/'v61')
        stages['v61'] = str(v61)
        write_json(state, stages)
    parent = frozen_source(Path(stages['v61']), source)
    if parent.historical != archived.historical:
        raise ValueError('Cached material selection assumes identical historical material groups.')
    if 'v62' not in stages:
        result = run(parent, 'full', choices, decision, opts, rankings, v62_shared, output,
                     {'palette_cache_reused': True, 'material_decision_cache_reused': True, 'new_material_api_requests': 0})
        stages['v62'] = str(result)
        stages['boxes_reached'] = [item['number'] for item in chain]
        stages['offline_wall_seconds'] = perf_counter()-started
        write_json(state, stages)
    print(stages)


if __name__ == '__main__':
    main()

"""Verify the immutable five-scene benchmark inputs before scheduling any paid work."""

from pathlib import Path

from scripts.study_m21_geometry import checked
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger

REPORT = Path('outputs/reports/m22-generalization')
SCENES = {'demo-building': 7972, 'spandet-kirke': 8627, 'museum-school-house': 22938,
          'house-low-density': 23880, 'exterior-capture-house': 56354}
METHODS = ('baseline', 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v6.1', 'v6.2')
ARCH = Path('outputs/reports')
LUNA = 'gpt-6-luna'


def indexed(group, key, *, nested=None):
    data = load_json(ARCH/group/'run_index.json')
    return Path((data[nested] if nested else data)[key])


def run_metadata(path):
    return {name: load_json(path/f'{name}.json') for name in ('run_config', 'input_manifest', 'metrics', 'status')}


def audit_scene(scene, entry):
    source = entry['conditions']['Baseline']['deployment']
    artifact = Path(source['block_data']).parent
    data = checked(artifact)
    if len(data.coordinates) != SCENES[scene]:
        raise ValueError(f'{scene} differs from its archived Baseline count.')
    bundle_path = Path(load_json(artifact/'input_manifest.json')['cache_dir'])
    bundle = load_json(bundle_path/'input_manifest.json')
    ply = Path(bundle['input_ply'])
    cfg = load_json(artifact/'run_config.json')
    photo = Path(cfg['reference_images'][0]['path'])
    if (sha256_file(ply) != bundle['identity']['ply_sha256'] or sha256_file(photo) != cfg['reference_images'][0]['sha256']
            or sha256_file(artifact/'block_data.npz') != bundle['initial_block_data_sha256']
            or sha256_file(bundle_path/'block_data.npz') != bundle['initial_block_data_sha256']
            or bundle['input_fingerprint'] != cfg['input_fingerprint'] or cfg['resolution'] != 64):
        raise ValueError(f'{scene} failed the source, reference or immutable bundle seal.')
    for name, digest in bundle['artifacts_sha256'].items():
        if sha256_file(bundle_path/name) != digest:
            raise ValueError(f'{scene} failed the immutable bundle hash for {name}.')
    gate = entry['quality_gate']
    if scene != 'demo-building' and (gate['status'] not in {'ready', 'ready_with_limitations'}
                                    or gate['input_fingerprint'] != bundle['input_fingerprint']):
        raise ValueError(f'{scene} failed the existing M-13 quality gate.')
    return {'scene': scene, 'name': cfg['scene']['display_name'], 'publisher': cfg['scene']['source_url'],
            'license': cfg['scene']['license'], 'reference': str(photo), 'reference_sha256': sha256_file(photo),
            'ply': str(ply), 'ply_sha256': bundle['identity']['ply_sha256'], 'input_fingerprint': bundle['input_fingerprint'],
            'baseline': str(artifact), 'bundle': str(bundle_path), 'baseline_sha256': bundle['initial_block_data_sha256'],
            'baseline_schematic_sha256': sha256_file(artifact/'building.schem'), 'dimensions': list(data.dimensions),
            'occupied': len(data.coordinates), 'geometry_gate': gate, 'transform': bundle['coordinate_transform'],
            'settings': bundle['identity']}


def verify_run(scene, method, artifact, baseline, reference, ply):
    data = checked(artifact)
    result = run_metadata(artifact)
    cfg, signed, metrics, status = (result[key] for key in ('run_config', 'input_manifest', 'metrics', 'status'))
    if status['status'] != 'completed' or cfg.get('resolution') != 64 or cfg.get('scene_id') != scene:
        raise ValueError(f'Incomplete or incompatible scene and resolution in {artifact}.')
    if cfg.get('method') not in ('baseline', 'llm') or cfg.get('sam') or cfg.get('grounding_provider') == 'sam':
        raise ValueError(f'Unexpected method or SAM in {artifact}.')
    actual = cfg.get('actual_model_id') or cfg.get('resolved_model_id')
    version = cfg.get('agent_version')
    if not version and cfg.get('experiment_config', {}).get('semantic_agent') == 'configs/agents/semantic_agent.yml':
        version = 'v1'
    if method != 'baseline' and (actual != LUNA or str(version).replace('_', '.') != method):
        raise ValueError(f'Model or version mismatch in {artifact}.')
    if method not in {'v6', 'v6.1', 'v6.2'}:
        if signed['identity']['ply_sha256'] != ply or metrics['initial_block_data_sha256'] != baseline:
            raise ValueError(f'Source data mismatch in {artifact}.')
        if method != 'baseline' and not any(photo['sha256'] == reference for photo in cfg.get('reference_images', [])):
            raise ValueError(f'Reference digest mismatch in {artifact}.')
    else:
        upstream_sha = signed.get('input_ply_sha256') or signed.get('source_ply_sha256')
        if upstream_sha != ply or signed['reference_sha256'] != reference:
            raise ValueError(f'Inherited source mismatch in {artifact}.')
        if method != 'v6.2' and metrics['initial_block_data_sha256'] != baseline:
            raise ValueError(f'Inherited baseline mismatch in {artifact}.')
        if method == 'v6.2' and signed['initial_sha256'] != baseline:
            raise ValueError(f'Frozen V6.1 baseline mismatch in {artifact}.')
    digest = sha256_file(artifact/'block_data.npz')
    if metrics.get('final_block_data_sha256') not in (None, digest):
        raise ValueError(f'Output digest mismatch in {artifact}.')
    return {'run': str(artifact), 'sha256': digest, 'schematic_sha256': sha256_file(artifact/'building.schem'),
            'model': actual, 'blocks': len(data.coordinates), 'code_revision': cfg.get('git_commit'),
            'config_sha256': sha256_file(artifact/'run_config.json')}


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    existing = REPORT/'experiment_matrix.json'
    if existing.is_file() and any(row['status'] in {'new', 'running', 'failed'} for row in load_json(existing)):
        raise ValueError('The existing M-22 matrix contains recorded runs. Preserve it and resume the individual scenes.')
    m13 = load_json(ARCH/'m13-generalization/run_index.json')
    ledger = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
    budget = ledger.summary(load_json(ledger.path))
    historical = {'v1': indexed('agent-pilot', 'Luna'), 'v2': indexed('agent-v2', 'Luna'),
                  'v4': indexed('agent-v4', 'V4 boxes', nested='runs'), 'v5': indexed('agent-v5', 'V5 boxes'),
                  'v6': indexed('agent-v6', 'V6 Boxes'), 'v6.1': indexed('agent-v6-1', 'V6.1 Full'),
                  'v6.2': indexed('agent-v6-2', 'full')}
    prior = load_json(ARCH/'agent-v3/prior_artifact_hashes.json')
    if any(sha256_file(Path(path)) != digest for path,digest in prior.items()):
        raise ValueError('Historical protected artifact hash mismatch.')
    scenes, rows = {}, []
    for scene in SCENES:
        entry = m13[scene]
        metadata = scenes[scene] = audit_scene(scene, entry)
        picks = {'baseline': Path(metadata['baseline']),
                 'v3': Path(entry['conditions']['Luna V3']['deployment']['block_data']).parent}
        if scene == 'demo-building':
            picks.update(historical)
        for method in METHODS:
            row = {'scene': scene, 'method': method, 'resolution': 64, 'baseline_sha256': metadata['baseline_sha256'],
                   'status': 'pending' if method in {'v1','v2','v4','v5','v6','v6.1','v6.2'} else 'unavailable'}
            if method in picks:
                try:
                    verified = verify_run(scene, method, picks[method], metadata['baseline_sha256'],
                                          metadata['reference_sha256'], metadata['ply_sha256'])
                    row.update(verified, status='reused')
                except (KeyError, OSError, ValueError) as error:
                    row.update(status='incompatible', reason=str(error), candidate=str(picks[method]))
            rows.append(row)
        print(scene, [(item['method'], item['status']) for item in rows if item['scene'] == scene], flush=True)
    write_json(REPORT/'scene_manifest.json', scenes)
    write_json(REPORT/'input_provenance.json', {'scenes': scenes, 'historical_hashes_checked': len(prior)})
    write_json(REPORT/'historical_reuse_manifest.json', {'conditions': rows,
               'supplementary': 'M-13 and M20/M21 retain separate SAM, other models and different resolutions.'})
    write_json(REPORT/'experiment_matrix.json', rows)
    before = REPORT/'budget_before.json'
    if not before.exists():
        write_json(before, budget)


if __name__ == '__main__':
    main()

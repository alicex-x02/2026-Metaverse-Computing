"""Re-evaluate the M-22.1 snapshot with the original M-22 evaluator."""

from math import isclose
from pathlib import Path
from shutil import copytree
from statistics import mean

from scripts.m22_audit import REPORT as ORIGINAL
from scripts.run_m22_recovery import REPORT, TARGETS
from scripts.study_m22_results import (
    OK,
    analyze,
    charts,
    common_reference,
    export,
    previews,
)
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.geometry.editing_preview import montage


def main():
    original = load_json(ORIGINAL/'experiment_matrix.json')
    recovery = load_json(REPORT/'updated_experiment_matrix.json')
    scenes = load_json(ORIGINAL/'scene_manifest.json')
    originals = {(row['scene'],row['method']):row for row in original}
    manifest = load_json(REPORT/'recovery_manifest.json')
    if manifest['original_matrix_sha256'] != sha256_file(ORIGINAL/'experiment_matrix.json'):
        raise ValueError('Original M-22 matrix seal changed.')
    for scene, metadata in scenes.items():
        a = common_reference(original, scene, metadata['dimensions'])
        b = common_reference(recovery, scene, metadata['dimensions'])
        if object_hash(a) != object_hash(b):
            raise ValueError(f'Common evaluation reference or voxel coordinates changed for {scene}.')
    rows, components = analyze(recovery, scenes)
    prior, _ = analyze(original, scenes)
    for row, old in zip(rows, prior, strict=True):
        if (row['scene'],row['method']) not in TARGETS and (row.keys()!=old.keys() or any(
                value != old[field] and (not isinstance(value,float) or not isinstance(old[field],float)
                or not isclose(value,old[field],rel_tol=1e-12,abs_tol=1e-12)) for field,value in row.items())):
            raise ValueError('An unchanged M-22 condition has different metrics.')
    export(rows, components, scenes, recovery, REPORT)
    figure_dir = REPORT/'figures'
    for item in recovery:
        key = (item['scene'],item['method'])
        if key not in TARGETS:
            if item != originals[key]:
                raise ValueError('A previously validated matrix row changed.')
            title = Path(item['scene'])/item['method'].replace('.','-')
            copytree(ORIGINAL/'figures'/title, figure_dir/title, dirs_exist_ok=True)
    previews(recovery, scenes, REPORT)
    trials = load_json(REPORT/'recovery_results.json')
    failures = []
    for trial in trials:
        scene, method = trial['scene'], trial['method']
        name = scenes[scene]['name']
        folder = figure_dir/scene
        target = folder/method.replace('.','-')
        current = target/'isometric.png'
        historical = ORIGINAL/'figures'/scene/method.replace('.','-')/'isometric.png'
        successes = trial['status'] in OK
        failures.extend([(f'{name} {method.upper()} original failure', historical),
                         (f'{name} {method.upper()} recovery {trial["status"]}', current)])
        views = [('Publisher reference', Path(scenes[scene]['reference'])),
                 ('Baseline', folder/'baseline/isometric.png'), ('Original failure', historical),
                 ('Recovery result', current)]
        if method == 'v6.2':
            views.extend([('V6.1 front', folder/'v6-1/front.png'), ('V6.1 top', folder/'v6-1/top.png')])
        if successes:
            views.extend([('Recovery front', target/'front.png'), ('Recovery top', target/'top.png')])
        montage(views, folder/f'{method.replace(".","-")}_recovery_before_after.png', 4, 350, 275)
        stats = next(row for row in rows if (row['scene'],row['method'])==(scene,method))
        trial['evaluation'] = stats
        if successes and (not stats['schematic_roundtrip'] or stats['invalid_unique_states']):
            raise ValueError(f'Recovery {scene} failed the Java state or export check.')
        if method == 'v6.2' and successes and stats['iou'] != 1:
            raise ValueError('Spandet V6.2 did not preserve exact occupancy.')
        if method == 'v2' and successes:
            initial = load_json(Path(trial['original_failure']['run'])/'run_config.json')
            recovered = load_json(Path(trial['run'])/'run_config.json')
            fields = ('policy_sha256', 'prompt_hashes', 'reference_images', 'input_fingerprint', 'grounding_provider')
            if any(initial[field] != recovered[field] for field in fields):
                raise ValueError('House V2 did not retain the original editing policy, prompts and inputs.')
            trial['verified_original_config_fields'] = {field: initial[field] for field in fields}
        stats['recovered'] = trial.get('recovered', False)
    montage(failures, figure_dir/'failure_case_gallery.png', 2, 485, 220)
    charts(rows, scenes, figure_dir, prefix='M-22.1 | ')
    compare = []
    for scene in scenes:
        if scene == 'demo-building':
            continue
        base, v62 = [next(row for row in rows if row['scene']==scene and row['method']==role)
                     for role in ('baseline','v6.2')]
        if v62['status'] in OK and base['common_scored_cells']==v62['common_scored_cells']:
            compare.append({'scene': scene, 'baseline': base['reference_equal_delta_e00'],
                            'v6.2': v62['reference_equal_delta_e00'], 'roles': v62['common_roles_scored']})
    write_json(REPORT/'recovery_results.json', trials)
    write_json(REPORT/'evaluation_summary.json', {'first_pass': 43, 'final': sum(row['status'] in OK for row in rows),
               'total':45, 'held_out_paired':compare, 'mean_baseline':mean(row['baseline'] for row in compare),
               'mean_v62':mean(row['v6.2'] for row in compare)})
    print(load_json(REPORT/'evaluation_summary.json'))


if __name__ == '__main__':
    main()

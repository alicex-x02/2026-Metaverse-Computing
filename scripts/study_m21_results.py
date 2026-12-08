"""Collect M-21 quantitative results and create offline and gameplay comparison figures."""

import csv
import re
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from scripts.study_m21_geometry import BASE, REPORT, SOURCE, checked, table, volume
from src.agents.canonicalization_agent_v61 import read_masks
from src.agents.grounding.canonicalization_v6 import local_states
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import M21_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.geometry.editing_preview import montage, render_view

matplotlib.use('Agg')
from matplotlib import pyplot as plt

FIG = REPORT/'figures'


def ledger_usage():
    ledger = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
    data = load_json(ledger.path)
    pairs = [p for p in data['requests'] if p['phase'] == M21_PHASE]
    http = [row for p in pairs for row in p.get('actual_http_rows', [])]
    outputs = [row for row in http if row['endpoint'] == 'responses']
    return {'phase': M21_PHASE, 'accounted_usd': round(sum(p['accounted_usd'] for p in pairs), 10),
            'http_requests': len(http), 'generation_requests': len(outputs),
            'status_counts': dict(Counter(x['status'] for x in outputs)),
            'input_tokens': sum(r['input_tokens'] or 0 for r in outputs),
            'output_tokens': sum(r['output_tokens'] or 0 for r in outputs),
            'reasoning_tokens': sum(r['reasoning_tokens'] or 0 for r in outputs),
            'generation_estimate_usd': sum(p.get('generation_estimate_usd') or 0 for p in pairs),
            'by_run': {run: sum(p['accounted_usd'] for p in pairs if p['run'] == run) for run in {p['run'] for p in pairs}},
            'settled_campaign': BudgetLedger.summary(data), 'material_selection_api_calls': 0,
            'ledger_sha256': sha256_file(ledger.path)}


def cropped(path, mask, target):
    with np.load(path.with_suffix('.pixels.npz'), allow_pickle=False) as projection:
        pixels = projection['block_index']
    selected = np.flatnonzero(mask.ravel())+1
    yy, xx = np.where(np.isin(pixels, selected))
    if len(xx):
        with Image.open(path) as image:
            image.crop((max(0, int(xx.min())-22), max(0, int(yy.min())-22),
                        min(image.width, int(xx.max())+23), min(image.height, int(yy.max())+23))).save(target)
        return target
    return path


def report_pair(res, archive, agent, figures, score_tables, groups):
    baseroot = BASE/f'resolution_{res}'
    baseline, edited = checked(baseroot), checked(agent)
    if not np.array_equal(baseline.coordinates, edited.coordinates):
        raise ValueError('Primary V6.2 output changed the audited occupancy.')
    initial, final = map(local_states, (baseline, edited))
    changed = [cell for cell in initial if initial[cell] != final[cell]]
    palette = dict(archive['palette']['rgb'])
    palette_manifest = load_json(agent/'resolved_palette_metadata.json')
    for state in final.values():
        if state not in palette and state in palette_manifest:
            palette[state] = palette_manifest[state]['face_stats']['north']['rgb']
    masks = read_masks(agent/'revised_component_masks.npz')
    protected = np.logical_or.reduce(list(read_masks(agent/'protected_masks.npz').values()))
    unresolved = np.logical_or.reduce(list(read_masks(agent/'unresolved_voxels.npz').values()))
    if any(protected[cell] for cell in changed):
        raise ValueError('A primary edit touched a protected voxel.')
    metrics = load_json(agent/'material_evaluation.json')
    appearance = REPORT/f'agent_v62_r{res}'/'appearance.png'
    appearance.parent.mkdir(exist_ok=True)
    render_view(edited, 'isometric', appearance, palette)
    figures['four_condition'].append((f'Baseline R{res}', REPORT/f'baseline_r{res}/isometric.png'))
    figures['four_condition'].append((f'Agent V6.2 Full R{res}', appearance))
    segmentation = appearance.with_name('segmentation.png')
    render_view(edited, 'isometric', segmentation, palette, masks={k: np.argwhere(v) for k,v in masks.items()})
    figures['component_segmentation'].append((f'R{res} predicted component masks', segmentation))
    diagnostic = appearance.with_name('committed_edits_vs_baseline.png')
    render_view(edited, 'isometric', diagnostic, palette, diff={xyz: [186,78,35] for xyz in changed})
    figures['committed_edit_masks'].append((f'R{res} changed material cells | {len(changed):,}', diagnostic))
    figures['reference_materials'].append((f'R{res} fixed-policy appearance', appearance))
    detail_view = appearance.with_name('roof-observation.png')
    render_view(edited, 'opposite-isometric', detail_view, palette, direction=(1,.85,1))
    for role in ('main_roof', 'raised_roof'):
        mask = masks[role]
        note = 'predicted mask'
        if not mask.any():
            mask = volume(edited) & (np.arange(edited.dimensions[1])[None,:,None] >= edited.dimensions[1]*.86)
            note = 'upper geometry only | unresolved'
        file = cropped(detail_view, mask, appearance.with_name(f'{role}-crop.png'))
        figures['roof_spire_detail'].append((f'R{res} {role} | {note}', file))
    occupancy = volume(baseline)
    union = np.logical_or.reduce(list(masks.values()))
    hierarchy = load_json(agent/'hierarchical_component_registry.json')
    coverage = [{'resolution': res, 'role': key, 'predicted_mask_cells': int(mask.sum()),
                 'fraction_of_occupied': float(mask.sum()/len(initial)), 'independent_segmentation_accuracy': None}
                for key,mask in masks.items()]
    coverage.append({'resolution': res, 'role': 'all', 'predicted_mask_cells': int(union.sum()),
                     'fraction_of_occupied': float(union.sum()/len(initial)),
                     'unresolved_voxels': int((unresolved & occupancy).sum()), 'protected_voxels': int((protected & occupancy).sum()),
                     'identified_hierarchy_entries': len(hierarchy),
                     'deferred_hierarchy_entries': sum(r['status'] == 'deferred' for r in hierarchy.values())})
    material = []
    for group, roles in groups.items():
        scores = score_tables[group]['all']
        for role in roles:
            result = metrics['components'][role]
            points = map(tuple, np.argwhere(masks[role] & ~(protected | unresolved)).tolist())
            before = Counter(initial[cell] for cell in points)
            comparable = sum(count for state,count in before.items() if state in scores)
            weighted = sum(count*scores[state]['components'][role] for state,count in before.items() if state in scores)
            material.append({'resolution': res, 'role': role, 'canonical_block': result['block'],
                    'selected_delta_e_00_reference_fit_proxy': result['delta_e_00'], 'canonical_ratio': result['canonical_ratio'],
                    'eligible_cells': result['editable'], 'family': result['family'],
                    'suitability_penalty': result['suitability_penalty'], 'baseline_scored_cells': comparable,
                    'baseline_total_cells_on_predicted_mask': sum(before.values()),
                    'baseline_scored_subset_delta_e_00': weighted/comparable if comparable else None})
    material.append({'resolution': res, 'role': 'aggregate', 'selected_delta_e_00_reference_fit_proxy': metrics['mean_equal'],
                     'voxel_weighted_delta_e_00': metrics['weighted_by_editable_voxels']})
    info = {'changed_from_baseline': len(changed), 'occupied': len(edited.coordinates), 'iou_with_matching_baseline': 1.0,
            'block_data_sha256': sha256_file(agent/'block_data.npz'), 'building_schem_sha256': sha256_file(agent/'building.schem'),
            'directory': str(agent)}
    return coverage, material, info


def native_figures():
    shots = REPORT/'minecraft/screenshots'
    if not (shots/'capture_index.json').is_file():
        return
    for title, names in {'baseline_resolution': ('baseline-r64', 'baseline-r128'),
                         'agent_resolution': ('v62-r64', 'v62-r128'), 'r128_editing': ('baseline-r128', 'v62-r128'),
                         'facade_detail': ('baseline-r64-facade', 'baseline-r128-facade', 'v62-r64-facade', 'v62-r128-facade'),
                         'actual_scale': ('actual-scale', 'agent-actual-scale'),
                         'high_resolution_exhibition': ('overview', 'actual-scale')}.items():
        if all((shots/f'{name}.png').is_file() for name in names):
            montage([(name, shots/f'{name}.png') for name in names], FIG/f'minecraft_{title}.png', 2, 800, 470)


def peak_kib(name):
    path = REPORT/'manifests'/f'{name}.txt'
    if path.is_file() and (match := re.search(r'Maximum resident set size \(kbytes\): (\d+)', path.read_text(encoding='utf-8'))):
        return int(match[1])
    return None


def efficiency(provenance, stages, cost):
    rows = []
    for res, record in provenance['archive'].items():
        benchmark = REPORT/'geometry_diagnostics'/f'benchmark_r{res}.json'
        rows.append({'stage': f'CPU baseline R{res}', 'seconds': record['replay_report_seconds'],
                     'voxelization_median_seconds': load_json(benchmark)['median_seconds'] if benchmark.is_file() else None,
                     'peak_kib': peak_kib(f'benchmark_r{res}'), 'new_generation_requests': 0, 'accounted_usd': 0})
    for version in ('v6', 'v61'):
        root = Path(stages[version])
        rows.append({'stage': f'{version} offline R128', 'seconds': load_json(root/'metrics.json')['runtime_seconds'],
                     'last_iteration': load_json(root/'final_checkpoint.json')['number'],
                     'new_generation_requests': 0, 'accounted_usd': 0})
    rows.append({'stage': 'V6.2 material R128',
                 'seconds': load_json(Path(stages['v62'])/'runtime_report.json')['export_and_verification_wall_seconds'],
                 'new_generation_requests': 0, 'accounted_usd': 0})
    for attempt in ('luna_boxes_time', 'luna_boxes_retry_time'):
        path = REPORT/'manifests'/f'{attempt}.txt'
        if path.is_file() and (elapsed := re.search(r'Elapsed \(wall clock\) time .*: (\S+)', path.read_text(encoding='utf-8'))):
            seconds = sum(float(n)*60**i for i,n in enumerate(reversed(elapsed[1].split(':'))))
            run_cost = next((v for key,v in cost['by_run'].items() if ('-retr-' in key) == ('retry' in attempt)), None)
            rows.append({'stage': attempt, 'seconds': seconds, 'peak_kib': peak_kib(attempt), 'accounted_usd': run_cost})
    deployment = REPORT/'minecraft/placement_results.json'
    if deployment.is_file():
        for name, row in load_json(deployment).items():
            rows.append({'stage': f'Minecraft {name}', 'seconds': row['deployment_seconds'],
                         'new_generation_requests': 0, 'accounted_usd': 0})
    table(REPORT/'metrics/runtime_metrics.csv', rows)
    fig, (times, money) = plt.subplots(ncols=2, figsize=(13, 5), layout='constrained')
    labels = [row['stage'] for row in rows]
    times.barh(labels, [row['seconds'] for row in rows], color='#31788b')
    times.invert_yaxis()
    times.set_xlabel('Elapsed seconds (different stages)')
    money.barh(['First Boxes attempt', 'Bounded retry', 'Cached material decision'],
               [next((v for k,v in cost['by_run'].items() if '-retr-' not in k), 0),
                next((v for k,v in cost['by_run'].items() if '-retr-' in k), 0), 0], color='#a35a39')
    money.set_xlabel('Conservatively accounted USD')
    fig.savefig(FIG/'runtime_api_cost.png', dpi=160)
    plt.close(fig)


def boxes_evidence(root):
    rows = []
    for folder in sorted(root.glob('iteration_*')):
        if not (folder/'grounding_results.json').is_file():
            continue
        semantic = load_json(folder/'component_registry.json')
        for key, item in load_json(folder/'grounding_results.json').get('fused', {}).items():
            rows.append({'checkpoint': folder.name, 'instance': key, 'role': semantic[key]['structural_role'],
                         'basis': item['basis'], 'accepted': len(item['accepted']),
                         'used_as_frozen_v6_seed': folder.name == 'iteration_001'})
    if rows:
        table(REPORT/'metrics/boxes_seed_evidence.csv', rows)


def main():
    provenance = load_json(REPORT/'input_provenance.json')
    stages = load_json(REPORT/'agent_v62_r128/stage_index.json')
    paths = {64: Path(provenance['v62_r64']['source']).parent, 128: Path(stages['v62'])}
    score_tables = load_json(paths[64]/'candidate_rankings.json')
    groups = load_json(paths[64]/'material_inheritance.json')
    figures = {k: [] for k in ('four_condition', 'component_segmentation', 'committed_edit_masks', 'roof_spire_detail')}
    figures['reference_materials'] = [('Publisher reference | unregistered', FIG/'publisher_reference.png')]
    semantic, materials, conditions = [], [], {}
    for res, path in paths.items():
        sr, mr, conditions[str(res)] = report_pair(res, provenance['archive'][str(res)], path, figures, score_tables, groups)
        semantic.extend(sr)
        materials.extend(mr)
    for key, panels in figures.items():
        montage(panels, FIG/f'{key}.png', 2, 660, 480)
    with (REPORT/'metrics/geometry_baselines.csv').open(encoding='utf-8', newline='') as stream:
        baseline = list(csv.DictReader(stream))
    table(REPORT/'metrics/geometry_metrics.csv', [item for row in baseline for item in (
          {**row, 'within_resolution_occupancy_iou': 1.0},
          {**row, 'condition': f'agent_v62_r{row["resolution"]}', 'within_resolution_occupancy_iou': 1.0})])
    table(REPORT/'metrics/semantic_metrics.csv', semantic)
    table(REPORT/'metrics/material_metrics.csv', materials)
    boxes_evidence(Path(stages['boxes']))
    history = Path(load_json(Path('outputs/reports/agent-v6-1/run_index.json'))['V6.1 Full'])
    series = {64: history, 128: Path(stages['v61'])}
    fig, ax = plt.subplots(figsize=(8, 4))
    for res, path in series.items():
        rows = load_json(path/'iteration_metrics.json')
        ax.plot([r['number'] for r in rows], [r['assigned']/conditions[str(res)]['occupied'] for r in rows],
                '-o', label=f'R{res} assigned / occupied')
    ax.set(xlabel='Actual V6.1 iteration', ylabel='Predicted mask coverage', ylim=(0,1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG/'refinement_trajectory.png', dpi=160)
    plt.close(fig)
    cost = ledger_usage()
    write_json(REPORT/'api_usage.json', cost)
    efficiency(provenance, stages, cost)
    write_json(REPORT/'experiment_manifest.json', {'scene': 'Seem Kirke', 'model': 'gpt-6-luna', 'grounding': 'boxes',
              'reference': str(SOURCE/'reference_images/seem_reference.webp'), 'agent_conditions': conditions,
              'baseline_conditions': {key: value['folder'] for key,value in provenance['archive'].items()},
              'stage_index': stages, 'paid_material_retrieval': 'verified archive reuse', 'functional_openings': None})
    native_figures()
    print({'conditions': conditions, 'm21_api_usd': cost['accounted_usd']})


if __name__ == '__main__':
    main()

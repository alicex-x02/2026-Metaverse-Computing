"""Analyze the verified M-22 conditions with a common frame for each scene."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean, median

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.color import deltaE_ciede2000

from scripts.m22_audit import METHODS, REPORT, SCENES
from scripts.study_m21_geometry import checked, table
from src.agents.grounding.canonicalization_v6 import local_states
from src.agents.material_retrieval_v62 import face_appearance
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import (
    M17_PHASE,
    M18_PHASE,
    M19_PHASE,
    M22_PHASE,
    M22_RECOVERY,
    PILOT_CAMPAIGN,
    BudgetLedger,
)
from src.experiments.registry import read_yaml
from src.geometry.editing_preview import BACKGROUND, INK, VIEWS, montage, render_view
from src.minecraft.block_data import split_block_state

matplotlib.use('Agg')
from matplotlib import pyplot as plt

OK = {'new', 'reused'}
IMAGE = REPORT/'figures'
DIRECTIONS = {**VIEWS, 'opposite_isometric': (1, .85, 1)}
BASE_COLS = ('scene', 'method', 'status')
GEOMETRY = ('occupied', 'added', 'removed', 'iou', 'changed_states', 'unique_block_ids',
            'unauthorized_writes', 'protected_unchanged', 'schematic_roundtrip', 'invalid_unique_states')
GROUNDING = ('supported_roles', 'grounded_roles', 'validated_roles', 'unresolved_supported_roles', 'predicted_mask_cells')
TIMING = ('runtime_seconds', 'equivalent_runtime_seconds', 'iterations', 'peak_cpu_memory_bytes')
COST = ('http_requests', 'generations', 'input_tokens', 'output_tokens', 'estimated_usd',
        'new_accounted_usd', 'historical_accounted_usd', 'equivalent_accounted_usd', 'count_only_denials')


def optional(run, name):
    path = run/name
    return load_json(path) if path.is_file() else {}


def evidence_metrics(run):
    candidates = [optional(run, name) for name in ('validation_report.json', 'geometry_validation_report.json')]
    validation = next((item for item in candidates if item), {})
    registry = optional(run, 'component_registry.json') or optional(run, 'semantic_component_registry.json')
    if not registry and (best := optional(run, 'best_checkpoint.json')):
        registry = optional(Path(best['path']), 'component_registry.json')
    grounding = optional(run, 'grounding_results.json')
    fused = grounding.get('fused', {}) if isinstance(grounding, dict) else {}
    if not fused and (best := optional(run, 'best_checkpoint.json')):
        source = optional(Path(best['path']), 'grounding_results.json')
        fused = source.get('fused', {}) if isinstance(source, dict) else {}
    present = {key for key, item in registry.items() if isinstance(item, dict) and item.get('presence') == 'present'} if isinstance(registry, dict) else set()
    grounded = {key for key in present if fused.get(key, {}).get('accepted')}
    if not fused and (semantic := optional(run, 'semantic_3d_registry.json')):
        grounded = {key for key in present if semantic.get(key, {}).get('voxels', 0)}
    mask_path = next((run/name for name in ('revised_component_masks.npz', 'completed_component_masks.npz')
                      if (run/name).is_file()), None)
    predicted = None
    if mask_path:
        with np.load(mask_path, allow_pickle=False) as archive:
            predicted = sum(int(mask.sum()) for mask in archive.values())
    iterations = optional(run, 'iteration_metrics.json')
    metrics = optional(run, 'metrics.json')
    runtime = optional(run, 'runtime_report.json')
    time = next((metrics[key] for key in ('runtime_seconds', 'seconds', 'wall_seconds') if key in metrics), None)
    if time is None and runtime:
        time = sum(value for key,value in runtime.items() if key.endswith('_seconds') and isinstance(value, (float, int)))
    return {
        'unauthorized_writes': validation.get('unauthorized_writes'),
        'protected_unchanged': validation.get('protected_unchanged', validation.get('protected_and_unresolved_states_equal')),
        'supported_roles': len(present) if registry else None, 'grounded_roles': len(grounded) if registry else None,
        'validated_roles': len(grounded) if registry else None,
        'unresolved_supported_roles': len(present-grounded) if registry else None, 'predicted_mask_cells': predicted,
        'runtime_seconds': time, 'iterations': sum(row.get('number', 0)>0 for row in iterations)
        if isinstance(iterations, list) else None,
        'peak_cpu_memory_bytes': metrics.get('peak_cpu_memory_bytes'),
    }


def api_rows(row, requests):
    identifiers = set()
    if row.get('run'):
        identifiers.add(Path(row['run']).name)
    if row.get('shared'):
        identifiers.add(f"{row['scene']}-{row['method']}")
    shared_phase = {'v6': M17_PHASE, 'v6.1': M18_PHASE, 'v6.2': M19_PHASE}.get(row['method'])
    paid_phases = {M22_PHASE, M22_RECOVERY} if row.get('original_failure') else {M22_PHASE}
    if row.get('original_failure', {}).get('run'):
        identifiers.add(Path(row['original_failure']['run']).name)
    historical = [item for item in requests if item['phase'] not in {M22_PHASE, M22_RECOVERY} and (
        item['run'] in identifiers or row['status']=='reused' and row['scene']=='demo-building'
        and item['phase']==shared_phase)]
    matching = [item for item in requests if item['phase'] in paid_phases and item['run'] in identifiers]
    http = [entry for pair in matching for entry in pair.get('actual_http_rows', [])]
    generations = [entry for entry in http if entry['endpoint'] == 'responses']
    return {'http_requests': len(http), 'generations': len(generations),
            'count_only_denials': sum(item['status']=='budget_exceeded' for item in http
                                      if item['endpoint']=='responses.input_tokens.count'),
            'input_tokens': sum(item.get('input_tokens') or 0 for item in generations),
            'output_tokens': sum(item.get('output_tokens') or 0 for item in generations),
            'estimated_usd': sum(item.get('estimated_cost_usd') or 0 for item in generations),
            'new_accounted_usd': sum(pair['accounted_usd'] for pair in matching),
            'historical_accounted_usd': sum(pair['accounted_usd'] for pair in historical)}


def materials(states):
    counts = Counter(split_block_state(state)[0] for state in states.values())
    name, count = counts.most_common(1)[0]
    return counts, name, count/len(states)


def valid_java_state(state, registry):
    block, properties = split_block_state(state)
    if block not in registry or len(properties) != state.count('='):
        return False
    choices = registry[block].get('properties', {})
    return all(key in choices and value in choices[key] for key, value in properties.items())


def common_reference(matrix, scene, dimensions):
    row = next(row for row in matrix if row['scene'] == scene and row['method'] == 'v6.2')
    if row['status'] in OK:
        run = shared = Path(row['run'])
    else:
        parent = next(item for item in matrix if item['scene']==scene and item['method']=='v6.1')
        if not row.get('shared') or parent['status'] not in OK:
            return None
        run, shared = Path(parent['run']), Path(row['shared'])
        if not (shared/'reference_appearance.json').is_file():
            return None
    components = load_json(shared/'reference_appearance.json')['components']
    opts = read_yaml(Path('configs/agents/v6_2/materials.yml'))
    palette = load_json(shared/'resolved_palette_metadata.json')
    exclusion = np.zeros(tuple(dimensions), dtype=bool)
    for name in ('protected_masks.npz', 'unresolved_voxels.npz'):
        with np.load(run/name, allow_pickle=False) as archive:
            exclusion |= np.logical_or.reduce(list(archive.values()))
    with np.load(run/'revised_component_masks.npz', allow_pickle=False) as archive:
        masks = {role: np.argwhere(archive[role] & ~exclusion).tolist() for role in components}
    return components, opts, palette, masks


def appearance(states, common):
    if common is None:
        return [], None, None
    components, opts, palette, masks = common
    rows = []
    for role, positions in masks.items():
        family = role.rsplit('_', 1)[-1]
        counts = Counter(split_block_state(states.get(tuple(pos), 'minecraft:air'))[0] for pos in positions)
        values = [(count, float(deltaE_ciede2000(np.asarray(components[role]['lab']), np.asarray(
                   face_appearance(palette[block], opts['faces'][family])['lab']))))
                  for block, count in counts.items() if block in palette]
        observed = sum(count for count,_ in values)
        classified = [(name, count) for name,count in counts.most_common() if name in palette]
        dominant = classified[0][0] if classified else None
        dominant_family = palette[dominant]['family'] if dominant else None
        rows.append({'role': role, 'region_cells': len(positions), 'scored_cells': observed,
                     'delta_e00': sum(count*distance for count,distance in values)/observed if observed else None,
                     'unique_scored_materials': len(values),
                     'dominant_block': dominant, 'dominant_family': dominant_family,
                     'dominant_family_policy_penalty': opts['compatibility'][family].get(dominant_family),
                     'dominant_material_ratio': max((count for count,_ in values), default=0)/observed if observed else None})
    valid = [row for row in rows if row['delta_e00'] is not None]
    return rows, (mean(row['delta_e00'] for row in valid) if valid else None), (
        float(np.average([row['delta_e00'] for row in valid], weights=[row['scored_cells'] for row in valid])) if valid else None)


def analyze(matrix, scenes):
    requests = load_json(BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN).path)['requests']
    verified_java = Path('outputs/reports/agent-v6-2/shared')
    registry_path = verified_java/'minecraft_block_registry.json'
    expected = load_json(verified_java/'source_palette_manifest.json')['artifact_hashes'][registry_path.name]
    if sha256_file(registry_path) != expected:
        raise ValueError('The benchmark requires the pinned official Minecraft 1.19.2 state registry.')
    registry = load_json(registry_path)
    rows, component_rows, pipeline = [], [], {}
    for scene in SCENES:
        source = scenes[scene]
        original = local_states(checked(Path(source['baseline'])))
        common = common_reference(matrix, scene, source['dimensions'])
        for row in (item for item in matrix if item['scene'] == scene):
            key = {field: row[field] for field in BASE_COLS}
            out = {**key, **api_rows(row, requests)}
            method = row['method']
            direct = out['new_accounted_usd'] + out['historical_accounted_usd']
            if row.get('supplementary_run'):
                original_run = Path(row['supplementary_run']).name
                direct += sum(item['accounted_usd'] for item in requests if item['phase']==M22_PHASE
                              and item['run']==original_run and item['operation'] in
                              {'perception', 'localization_architecture', 'localization_details'})
            parents = {'v5': 'v4', 'v6': 'v5', 'v6.1': 'v6', 'v6.2': 'v6.1'}
            dependency_cost, dependency_time = pipeline.get((scene, parents.get(method)), (0, 0))
            out['equivalent_accounted_usd'] = dependency_cost+direct if row['status'] in OK else None
            if row['status'] in OK:
                run = Path(row['run'])
                if sha256_file(run/'block_data.npz') != row['sha256']:
                    raise ValueError(f'Matrix output changed: {run}')
                data = checked(run)
                current = local_states(data)
                counts, dominant, fraction = materials(current)
                shared = original.keys() & current.keys()
                by_role, equal, weighted = appearance(current, common)
                component_rows.extend({**key, **item} for item in by_role)
                out.update(evidence_metrics(run), occupied=len(current), added=len(current.keys()-original.keys()),
                           removed=len(original.keys()-current.keys()), iou=len(shared)/len(original.keys() | current.keys()),
                           changed_states=sum(original[pos]!=current[pos] for pos in shared), unique_block_ids=len(counts),
                           dominant_block=dominant, dominant_fraction=fraction, dimensions=' × '.join(map(str, data.dimensions)),
                           block_distribution=json.dumps(counts, sort_keys=True), schematic_roundtrip=True,
                           invalid_unique_states=sum(not valid_java_state(state, registry) for state in set(current.values())),
                           common_roles_scored=sum(item['scored_cells']>0 for item in by_role),
                           common_scored_cells=sum(item['scored_cells'] for item in by_role),
                           reference_equal_delta_e00=equal, reference_surface_delta_e00=weighted)
            seconds = out.get('runtime_seconds')
            equivalent_seconds = (dependency_time+seconds if dependency_time is not None and seconds is not None else None)
            out['equivalent_runtime_seconds'] = equivalent_seconds
            pipeline[scene, method] = (dependency_cost+direct, equivalent_seconds)
            rows.append(out)
    return rows, component_rows


def card(path, label):
    image = Image.new('RGB', (860, 650), BACKGROUND)
    ImageDraw.Draw(image).text((430, 325), label, anchor='mm', fill=INK, font=ImageFont.load_default(size=40))
    image.save(path)


def previews(matrix, scenes, report=REPORT):
    image_dir = report/'figures'
    image_dir.mkdir(exist_ok=True)
    covers, comparisons, failures, references = [], [], [], []
    for scene, info in scenes.items():
        group = [item for item in matrix if item['scene'] == scene]
        reference = Path(info['reference'])
        references.append((info['name'], reference))
        ready = {item['method']: checked(Path(item['run'])) for item in group if item['status'] in OK}
        dimensions = tuple(max(data.dimensions[i] for data in ready.values()) for i in range(3))
        palette = load_json(Path(info['bundle'])/'conversion_report.json')['palette']['rgb']
        extra = Path('outputs/reports/agent-v6-2/shared/resolved_palette_metadata.json')
        palette = {**palette, **{block: value['face_stats'][next(iter(value['face_stats']))]['rgb']
                   for block,value in load_json(extra).items() if value.get('eligible') and block not in palette}}
        thumbnails, labels = {}, {}
        for item in group:
            method, status = item['method'], item['status']
            folder = image_dir/scene/method.replace('.', '-')
            folder.mkdir(parents=True, exist_ok=True)
            preview = folder/'isometric.png'
            if method in ready:
                data = replace(ready[method], dimensions=dimensions)
                for view, direction in DIRECTIONS.items():
                    path = folder/f'{view}.png'
                    if not path.is_file() or path.with_suffix('.placeholder').is_file():
                        render_view(data, view, path, palette, direction=direction)
                        path.with_suffix('.placeholder').unlink(missing_ok=True)
                for name, source_view, region in (
                        ('roof_close_up', 'top', (45, 90, 815, 590)),
                        ('wall_close_up', 'front', (75, 220, 785, 616)),
                        ('architectural_detail', 'opposite_isometric', (55, 104, 805, 585))):
                    with Image.open(folder/f'{source_view}.png') as original:
                        original.crop(region).save(folder/f'{name}.png')
                run = Path(item['run'])
                masks_path = next((run/name for name in ('revised_component_masks.npz', 'completed_component_masks.npz')
                                   if (run/name).is_file()), None)
                if masks_path and not (folder/'semantic_regions_preview.png').is_file():
                    with np.load(masks_path, allow_pickle=False) as archive:
                        masks = {role: np.argwhere(mask) for role,mask in archive.items() if mask.any()}
                    if masks:
                        render_view(data, 'isometric', folder/'semantic_regions_preview.png', palette, masks=masks)
            else:
                card(preview, f'{method.upper()} {status.upper()}')
                preview.with_suffix('.placeholder').touch()
                failures.append((f"{info['name']} · {method.upper()} · {status}", preview))
            thumbnails[method] = preview
            labels[method] = method.upper() + (' (recovered)' if item.get('recovered') else '')
            covers.append((f"{info['name']} · {labels[method]}", preview))
        name = 'seem_kirke' if scene == 'demo-building' else scene.replace('-', '_')
        montage([('Publisher reference', reference), *((labels[method], path) for method,path in thumbnails.items())],
                image_dir/f'{name}_evolution.png', 5, 350, 275)
        blind = list(thumbnails.items())
        Random(f'm22-{scene}').shuffle(blind)
        montage([('Publisher reference', reference), *((f'Condition {i+1}', path) for i,(_, path) in enumerate(blind))],
                image_dir/scene/'blind_comparison.png', 5, 350, 275)
        write_json(report/f'{scene}_blind_key.json', {str(i+1): method for i,(method,_) in enumerate(blind)})
        comparisons.extend(((f"{info['name']} · publisher", reference), (f"{info['name']} · Baseline", thumbnails['baseline']),
                            (f"{info['name']} · {labels['v6.2']}", thumbnails['v6.2'])))
    montage(references, image_dir/'dataset_overview.png', 5, 320, 265)
    montage(covers, image_dir/'all_buildings_all_versions.png', 9, 230, 175)
    montage(comparisons, image_dir/'baseline_vs_v62_all_buildings.png', 3, 430, 330)
    if failures:
        montage(failures, image_dir/'failure_case_gallery.png', 4, 405, 150)


def heatmap(rows, scenes, field, filename, title, *, status=False, image_dir=IMAGE):
    names = {scene: item['name'] for scene,item in scenes.items()}
    grid = {scene: {row['method']: row for row in rows if row['scene'] == scene} for scene in names}
    fig, ax = plt.subplots(figsize=(12.4, 4.6), layout='constrained')
    values = np.array([[grid[scene][method].get(field, np.nan) if grid[scene][method].get(field) is not None else np.nan
                        for method in METHODS] for scene in names], dtype=float)
    color = plt.get_cmap('BuGn').copy()
    color.set_bad('#e3e7ee')
    ax.imshow(values, aspect='auto', cmap=color, alpha=.65)
    for y,scene in enumerate(names):
        for x,method in enumerate(METHODS):
            number = values[y,x]
            label = ('recovered' if grid[scene][method].get('recovered') else grid[scene][method]['status']) if status else (
                f'{number:.4g}' if np.isfinite(number) else '—')
            ax.text(x, y, label, ha='center', va='center', fontsize=9)
    ax.set_xticks(range(len(METHODS)), [key.upper() for key in METHODS])
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_title(title, loc='left', fontsize=16)
    fig.savefig(image_dir/filename, dpi=145)
    plt.close(fig)


def export(rows, components, scenes, matrix, report=REPORT):
    table(report/'per_condition_metrics.csv', rows)
    for filename, keys in [('geometry', GEOMETRY), ('grounding', GROUNDING), ('runtime', TIMING), ('api_cost', COST)]:
        table(report/f'{filename}_metrics.csv', [{key: row.get(key) for key in (*BASE_COLS,*keys)} for row in rows])
    table(report/'material_metrics.csv', components)
    table(report/'per_building_summary.csv', [
        {'scene': scene, 'completed': sum(row['status'] in OK for row in rows if row['scene']==scene),
         'baseline_blocks': scenes[scene]['occupied'],
         **{row['method']: row['status'] for row in rows if row['scene']==scene}} for scene in SCENES])
    summary = []
    for subset, scene_filter in (('development', {'demo-building'}), ('generalization', set(SCENES)-{'demo-building'})):
        for method in METHODS:
            selected = [row for row in rows if row['method']==method and row['scene'] in scene_filter]
            valid = [row for row in selected if row['status'] in OK]
            scored = [row for row in valid if row['reference_equal_delta_e00'] is not None]
            scores = [row['reference_equal_delta_e00'] for row in scored]
            summary.append({'subset': subset, 'method': method, 'completed': len(valid), 'missing_or_failed': len(selected)-len(valid),
                            'iou_equal_mean': mean([row['iou'] for row in valid]) if valid else None,
                            'iou_median': median([row['iou'] for row in valid]) if valid else None,
                            'iou_range': max(row['iou'] for row in valid)-min(row['iou'] for row in valid) if valid else None,
                            'iou_voxel_weighted': float(np.average([row['iou'] for row in valid],
                                weights=[scenes[row['scene']]['occupied'] for row in valid])) if valid else None,
                            'appearance_buildings': len(scores), 'appearance_equal_mean': mean(scores) if scores else None,
                            'appearance_median': median(scores) if scores else None,
                            'appearance_voxel_weighted': float(np.average([row['reference_surface_delta_e00'] for row in scored],
                                weights=[row['common_scored_cells'] for row in scored])) if scored else None,
                            'appearance_range': max(scores)-min(scores) if scores else None})
    table(report/'method_summary.csv', summary)
    lookup = {(row['scene'], row['method']): row for row in rows}
    pairs = [('baseline', method) for method in METHODS[1:]] + [
        ('v3', 'v5'), ('v5', 'v6'), ('v6', 'v6.1')] + [(method, 'v6.2') for method in METHODS[1:-1]]
    contrasts = []
    for scene in SCENES:
        for left, right in pairs:
            a, b = lookup[scene,left], lookup[scene,right]
            first, second = (row.get('reference_equal_delta_e00') for row in (a,b))
            equal_support = a.get('common_scored_cells', 0) == b.get('common_scored_cells', 0)
            delta = second-first if first is not None and second is not None and equal_support else None
            contrasts.append({'scene': scene, 'first': left, 'second': right, 'paired_support': equal_support and delta is not None,
                              'appearance_delta_second_minus_first': delta,
                              'result': ('second_closer' if delta < 0 else 'first_closer' if delta > 0 else 'tie')
                              if delta is not None else 'unavailable'})
    table(report/'paired_comparisons.csv', contrasts)
    write_json(report/'failed_conditions.json', [row for row in matrix if row['status'] not in OK])
    if report != REPORT:
        return summary
    budgets = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
    data = load_json(budgets.path)
    usage = [pair for pair in data['requests'] if pair['phase'] == M22_PHASE]
    write_json(report/'budget_after.json', {**budgets.summary(data), 'm22_pairs': len(usage),
               'm22_http': sum(len(pair.get('actual_http_rows', [])) for pair in usage),
               'm22_input_tokens': sum(value.get('input_tokens') or 0 for pair in usage for value in pair.get('actual_http_rows', [])
                                       if value.get('endpoint') == 'responses'),
               'm22_output_tokens': sum(value.get('output_tokens') or 0 for pair in usage for value in pair.get('actual_http_rows', [])
                                        if value.get('endpoint') == 'responses'),
               'm22_estimated_usd': sum(pair.get('generation_estimate_usd') or 0 for pair in usage)})
    return summary


def charts(rows, scenes, image_dir=IMAGE, prefix=''):
    for row in rows:
        row['status_code'] = {'failed': 0, 'incompatible': 0, 'unavailable': 1, 'pending': 1, 'running': 1,
                              'new': 3, 'reused': 4}[row['status']]
    for key, filename, title in (
            ('status_code', 'complete_experiment_matrix', 'R64 benchmark status'),
            ('iou', 'geometry_preservation_comparison', 'Occupancy IoU versus the frozen Baseline'),
            ('predicted_mask_cells', 'component_grounding_comparison', 'Predicted assigned cells, where archived'),
            ('unique_block_ids', 'material_consistency_comparison', 'Distinct material IDs across the full building'),
            ('reference_equal_delta_e00', 'reference_color_error_comparison', 'Common-mask mean CIEDE2000 (lower is closer)'),
            ('common_roles_scored', 'architectural_material_comparison', 'Common reference roles with scored material evidence'),
            ('runtime_seconds', 'runtime_comparison', 'Archived runtime in seconds'),
            ('new_accounted_usd', 'api_cost_comparison', 'New conservative API accounting in USD'),
            ('changed_states', 'generalization_summary', 'Changed material states on shared occupied coordinates')):
        heatmap(rows, scenes, key, f'{filename}.png', prefix+title, status=key == 'status_code', image_dir=image_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args()
    matrix = load_json(REPORT/'experiment_matrix.json')
    scenes = load_json(REPORT/'scene_manifest.json')
    rows, components = analyze(matrix, scenes)
    export(rows, components, scenes, matrix)
    if not args.figures:
        return
    previews(matrix, scenes)
    charts(rows, scenes)


if __name__ == '__main__':
    main()

"""Reuse a sealed V5 seed and the frozen V6 policy in the M-22 benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from types import SimpleNamespace
from typing import Literal
from zipfile import ZipFile

import numpy as np
from openai import OpenAIError
from pydantic import create_model

from scripts import run_agent_v62
from scripts.m22_audit import LUNA, REPORT, SCENES, verify_run
from scripts.run_agent_v61 import CONFIG as ROOF_CONFIG
from src.agents import (
    canonicalization_agent_v61,
    frozen_material_agent_v62,
    material_retrieval_v62,
    roof_materials_v61,
)
from src.agents.canonicalization_agent_v6 import run
from src.agents.functional_agent import LiveDecision, image_input
from src.agents.functional_tools import EditPolicy
from src.agents.grounding.canonicalization_v6 import build_domains
from src.agents.grounding.steep_roof_v61 import infer
from src.agents.material_registry_v6 import (
    CONFIG,
    PROMPT,
    ROLES,
    MaterialPlan,
    role_entries,
    validate_plan,
)
from src.agents.openai_client import GenerationBudget, load_settings
from src.agents.refinement_v5 import resume_chain
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.experiments.budget import M22_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import model_settings, read_yaml
from src.experiments.schemas import MethodConfig
from src.geometry.editing_preview import montage
from src.minecraft.block_data import BlockData
from src.minecraft.palette_v62 import Assets

# Reviewed interiors on the publisher previews, scaled to the legacy 750-point grid.
# Image regions provide appearance evidence only and cannot supply or modify voxel masks.
PHOTO_SAMPLES = {
    'spandet-kirke': ((0, 22), {
        'main_wall': ((245, 356, 261, 386), 'Pale wall; avoid the framed openings.'),
        'main_roof': ((176, 302, 259, 323), 'Gray textured roof plane.'),
        'raised_roof': ((147, 221, 154, 241), 'Cool gray steep roof panel.'),
        'raised_wall': ((116, 318, 123, 354), 'Pale raised facade.'),
    }),
    'museum-school-house': ((550, 22), {
        'main_wall': ((812, 259, 850, 277), 'Cream painted siding on the facade.'),
        'main_roof': ((756, 252, 777, 261), 'Weathered shingles on the main slope.'),
    }),
    'house-low-density': ((0, 592), {
        'main_roof': ((261, 781, 315, 822), 'Warm tiled main roof plane on the large central building.'),
    }),
    'exterior-capture-house': ((550, 592), {
        'main_roof': ((800, 780, 836, 803), 'Dark textured shingles on the main roof.'),
    }),
}


def photo_samples(scene):
    (left, top), boxes = PHOTO_SAMPLES[scene]
    polygons, descriptions = {}, {}
    for role, ((x0, y0, x1, y1), description) in boxes.items():
        polygons[role] = [(round((x-left)*750/540), round((y-top)*750/540))
                          for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        descriptions[role] = description
    return polygons, descriptions


class SceneMaterialChoice(frozen_material_agent_v62.GroupDecision):
    group: str


class SceneMaterialPlan(frozen_material_agent_v62.Plan):
    selections: list[SceneMaterialChoice]


def material_plan_schema(groups):
    allowed = Literal[tuple(groups)]
    choice = create_model('AllowedMaterialChoice', __base__=SceneMaterialChoice, group=(allowed, ...))
    return create_model('AllowedMaterialPlan', __base__=SceneMaterialPlan, selections=(list[choice], ...))


def preflight():
    price = load_settings().prices[LUNA]
    policy = EditPolicy.model_validate(read_yaml(Path('configs/agents/v3/editing_policy.yml')))
    budget = GenerationBudget(policy.max_input_tokens, 1.)
    rows = [{'method': method, 'ceiling_input_tokens': policy.max_input_tokens, 'ceiling_output_tokens': tokens,
             'max_http_requests_per_scene': 2, 'upper_usd_per_scene': budget.estimate(price, policy.max_input_tokens, tokens)}
            for method, tokens in (('v6', 2600), ('v6.1', 2000), ('v6.2', 4000))]
    total = 4*sum(item['upper_usd_per_scene'] for item in rows)
    early = load_json(REPORT/'dry_run.json')['early_stage_upper_usd']
    if early+total > 1:
        raise ValueError('Combined advertised M-22 request ceilings exceed the $1 phase allocation.')
    write_json(REPORT/'dry_run_late.json', {'conditions': rows, 'late_ceiling_usd': total,
               'all_new_conditions_ceiling_usd': early+total})


def seed_source(scene, evidence, parent):
    baseline = Path(evidence['bundle'])/'block_data.npz'
    reference = Path(evidence['reference'])
    if (sha256_file(baseline), sha256_file(reference)) != (evidence['baseline_sha256'], evidence['reference_sha256']):
        raise ValueError('V6 source or publisher reference no longer matches the signed R64 input.')
    best = load_json(Path(parent)/'best_checkpoint.json')
    identity = best['identity']
    if (identity['initial_sha256'] != evidence['baseline_sha256'] or identity['model'] != LUNA
            or identity['references'] != [evidence['reference_sha256']]):
        raise ValueError('V5 checkpoint does not match the scene, reference and Luna baseline.')
    chain = resume_chain(Path(best['path']), identity)
    if len(chain) < 2:
        raise ValueError('V5 did not seal the first grounded checkpoint required by V6.')
    seed = Path(chain[1]['path'])
    if not (seed/'grounding_results.json').is_file():
        raise ValueError('The sealed V5 checkpoint lacks the original grounding artifact.')
    opts = read_yaml(CONFIG)
    opts.update(scene=scene, baseline=str(baseline), baseline_sha256=evidence['baseline_sha256'],
                input_ply=evidence['ply'], input_ply_sha256=evidence['ply_sha256'], reference=str(reference),
                reference_sha256=evidence['reference_sha256'], occupied_count=evidence['occupied'], seed_index=str(parent))
    semantics = load_json(seed/'component_registry.json')
    rgb = load_json(Path(evidence['bundle'])/'conversion_report.json')['palette']['rgb']
    return SimpleNamespace(opts=opts, baseline=baseline, reference=reference, data=BlockData.load_npz(baseline),
                           seed=seed, entries=role_entries(semantics), semantics=semantics, render_palette=rgb,
                           colors={key: rgb[key] for key in opts['surface_materials']}, config=CONFIG)


def live_client(shared, tokens, phase=M22_PHASE):
    profile, issue = model_settings(Path.cwd(), MethodConfig(method='llm', mode='live'), 'gpt_a')
    if issue or not profile or profile.model_id != LUNA:
        raise ValueError('M-22 late decisions require the verified Luna alias.')
    policy = EditPolicy.model_validate({**read_yaml(Path('configs/agents/v3/editing_policy.yml')),
                                       'max_output_tokens': tokens, 'max_requests': 2})
    context = SimpleNamespace(model=profile.model_copy(update={'api_budget_usd': .03, 'max_output_tokens': tokens}),
                              root=Path.cwd(), live_opt_in=True, output_dir=shared,
                              campaign_id=PILOT_CAMPAIGN, budget_phase=phase)
    decision = LiveDecision(context, policy, shared)
    decision.run_id = f'{shared.parent.name}-{shared.name}'
    return decision, profile


def run_v6(scene, evidence, parent, shared):
    source = seed_source(scene, evidence, parent)
    domains = build_domains(source)
    if not any(domains.seed[key].any() for key in source.entries):
        raise ValueError('The sealed first V5 checkpoint supplies no supported V6 exterior seeds.')
    shared.mkdir(parents=True, exist_ok=False)
    decision, profile = live_client(shared, 2600)
    payload = {'components': source.entries, 'java_full_cube_palette_rgb': source.colors}
    prompt = PROMPT.read_text(encoding='utf-8') + '\n' + json.dumps(payload, ensure_ascii=False)
    response = decision.request('canonical_materials', prompt, MaterialPlan, (image_input(source.reference),))
    write_json(shared/'api_summary.json', decision.usage())
    components = validate_plan(response, source.entries, source.colors)
    identity = {'model_id': LUNA, 'reasoning_effort': profile.reasoning_effort,
                'baseline_sha256': evidence['baseline_sha256'], 'reference_sha256': evidence['reference_sha256'],
                'cached_perception_sha256': object_hash(source.semantics), 'prompt_sha256': sha256_file(PROMPT),
                'palette_sha256': object_hash(source.colors)}
    registry = {'identity': identity, 'components': components}
    registry_path = shared/'canonical_material_registry.json'
    write_json(registry_path, registry)
    return run(source, registry, registry_path, REPORT/'runs', 'boxes')


def run_v61(scene, evidence, sources, shared):
    source = seed_source(scene, evidence, sources['v5']['run'])
    history = Path(sources['v6']['run'])
    best = load_json(history/'best_checkpoint.json')
    selected = Path(best['path'])
    final = load_json(history/'final_checkpoint.json')
    resume_chain(Path(final['path']), final['identity'])
    masks = history/'completed_component_masks.npz'
    seal = load_json(selected/'agent_memory.json')['mask_file_sha256']
    if sha256_file(masks) != seal:
        raise ValueError('V6 public masks differ from the sealed checkpoint.')
    old = canonicalization_agent_v61.read_masks(masks)
    frozen = canonicalization_agent_v61.read_masks(history/'frozen_evaluation_masks.npz')
    domains = build_domains(source)
    if not all(np.array_equal(mask, domains.eligible[key]) for key, mask in frozen.items()):
        raise ValueError('Original V6 candidate domain did not reproduce.')
    polygons, _ = photo_samples(scene)
    choices = dict.fromkeys(ROLES)
    choices.update({key: row['canonical_block'] for key, row in
                    load_json(history/'canonical_material_registry.json')['components'].items()})
    roof_roles = {key: polygons[key] for key in ('main_roof', 'raised_roof')
                  if key in polygons and key in source.entries and old[key].any()}
    if not roof_roles:
        raise ValueError('V6 did not publish a supported roof mask paired with photo evidence.')
    opts = read_yaml(ROOF_CONFIG)
    source.generic_hierarchy = True
    source.steep_roof = 'raised_roof' in roof_roles and source.entries['raised_roof']['semantic_type'] == 'spire'
    roof = infer(source.data, domains, opts, steep=source.steep_roof)
    evidence = roof_materials_v61.prepare_evidence(source, opts, shared, roof_roles)
    decision, _ = live_client(shared, 2000)
    prompt = roof_materials_v61.PROMPT.read_text(encoding='utf-8')
    prompt += ('\nUse only the supplied roof samples. For any missing roof, describe it as unverified and '
               'leave its override null. Keep existing materials for unobserved roles.\n')
    payload = {'historical_materials': choices, 'reference_samples': evidence['reference_regions'],
               'textures': evidence['candidates'],
               'selectable': [key for key, item in evidence['candidates'].items() if item['selectable']]}
    photos = [source.reference, *(Path(item['file']) for item in evidence['reference_regions'].values()),
              shared/'texture_palette.png']
    response = decision.request('roof_material_inheritance', prompt+json.dumps(payload),
                                roof_materials_v61.RoofDecision, tuple(map(image_input, photos)))
    write_json(shared/'api_summary.json', decision.usage())
    selected_choices = roof_materials_v61.material_choices(response, choices, evidence)
    for role in ('main_roof', 'raised_roof'):
        if role not in roof_roles:
            selected_choices[role] = choices[role]
    write_json(shared/'canonical_material_registry.json', {'decision': response.model_dump(),
               'components': selected_choices, 'reference_sha256': evidence['reference_sha256']})
    return canonicalization_agent_v61.run(source, opts, roof, domains, history, old, frozen, shared, selected_choices,
                                         'full', REPORT)


def verified_palette(shared):
    source = run_agent_v62.REPORT/'shared'
    manifest = load_json(source/'source_palette_manifest.json')
    if (manifest['identity']['version'] != '1.19.2'
            or tuple(manifest[key] for key in ('registered', 'resolved', 'eligible')) != (933, 930, 102)):
        raise ValueError('Minecraft texture and behavior registry differs from the frozen 1.19.2 palette.')
    client = Path(manifest['client_jar'])
    with client.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha1').hexdigest() != manifest['identity']['client_sha1']:
            raise ValueError('Minecraft client JAR failed the original palette manifest digest.')
    for name, expected in manifest['artifact_hashes'].items():
        if sha256_file(source/name) != expected:
            raise ValueError(f'Frozen palette artifact {name} changed.')
        copyfile(source/name, shared/name)
    copyfile(source/'source_palette_manifest.json', shared/'source_palette_manifest.json')
    return load_json(shared/'resolved_palette_metadata.json'), client


def run_v62(scene, evidence, sources, shared, *, cached=None, phase=M22_PHASE, report=REPORT):
    parent = Path(sources['v6.1']['run'])
    frozen = frozen_material_agent_v62
    read_masks = canonicalization_agent_v61.read_masks
    signed = load_json(parent/'input_manifest.json')
    best = load_json(parent/'best_checkpoint.json')
    last = load_json(parent/'final_checkpoint.json')
    resume_chain(Path(last['path']), last['identity'])
    selected = Path(best['path'])
    if (sha256_file(parent/'block_data.npz') != best['output_sha256']
            or sha256_file(parent/'revised_component_masks.npz') != load_json(selected/'agent_memory.json')['scope_sha256']):
        raise ValueError('V6.1 published block data or ownership no longer matches its selected checkpoint.')
    masks = read_masks(parent/'revised_component_masks.npz')
    excluded = np.logical_or.reduce([*read_masks(parent/'protected_masks.npz').values(),
                                     *read_masks(parent/'unresolved_voxels.npz').values()])
    polygons, descriptions = photo_samples(scene)
    masks = {key: mask for key, mask in masks.items() if key in polygons and (mask & ~excluded).any()}
    if not masks:
        raise ValueError('Frozen masks supply no verified editable cells for reviewed reference roles.')
    shared.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    historical = load_json(parent/'canonical_material_registry.json')['components']
    source = SimpleNamespace(root=parent, masks=masks, excluded=excluded, reference=Path(evidence['reference']),
        data=BlockData.load_npz(parent/'block_data.npz'), historical=historical, input_manifest=signed,
        hashes={key: sha256_file(parent/key) for key in (*frozen.FILES, 'block_data.npz', 'building.schem',
                'best_checkpoint.json', 'canonical_material_registry.json')}, experiment='m22', scene=scene, resolution=64)
    opts = read_yaml(run_agent_v62.CONFIG)
    opts['groups'] = {key: [key] for key in masks}
    opts['group_families'] = {key: key.rsplit('_', 1)[-1] for key in masks}
    sheets = [shared/f'{group}_texture.png' for group in masks]
    if cached is None:
        palette, client_jar = verified_palette(shared)
        refs = material_retrieval_v62.reference(source.reference, shared, {key: [polygons[key]] for key in masks}, descriptions)
        tables = material_retrieval_v62.rankings(palette, refs, opts, historical, shared)
        with ZipFile(client_jar) as archive:
            material_retrieval_v62.swatch_assets(Assets(archive), palette, {row['block'] for table in tables.values()
                                                 for row in table['shortlist']}, shared/'swatches')
        for (group, table), sheet in zip(tables.items(), sheets, strict=True):
            montage([(run_agent_v62.label(row), material_retrieval_v62.swatch(shared, row['block']))
                     for row in table['shortlist']], sheet, 2, 380, 100)
    else:
        manifest = load_json(run_agent_v62.REPORT/'shared/source_palette_manifest.json')
        if load_json(cached/'source_palette_manifest.json') != manifest or any(
                sha256_file(cached/name) != digest for name, digest in manifest['artifact_hashes'].items()):
            raise ValueError('Recovery requires the original verified Java 1.19.2 palette.')
        appearance = load_json(cached/'reference_appearance.json')
        refs = appearance['components']
        palette = load_json(cached/'resolved_palette_metadata.json')
        tables = load_json(cached/'candidate_rankings.json')
        if (appearance['reference_sha256'] != sha256_file(source.reference)
                or set(refs) != set(masks) or set(tables) != set(masks)
                or load_json(cached/'application_scope.json')['groups'] != opts['groups']):
            raise ValueError('Cached appearance and grouping differ from the sealed recovery inputs.')
        for role in masks:
            expected = material_retrieval_v62.retrieve(palette, refs, opts['group_families'][role], [role], opts, historical[role])
            if tables[role] != expected:
                raise ValueError(f'Cached candidate rankings no longer verify for {role}.')
        for name in (*frozen.SHARED, *(sheet.name for sheet in sheets), *(Path(item['crop']).name for item in refs.values())):
            copyfile(cached/name, shared/name)
        original = SceneMaterialPlan.model_validate(load_json(cached/'live_responses/01_palette_selection.json'))
        try:
            choices = frozen.validate_plan(original, tables, historical, opts)
        except ValueError as error:
            write_json(shared/'archived_response_review.json', {'reusable': False, 'reason': str(error)})
        else:
            write_json(shared/'archived_response_review.json', {'reusable': True})
            return frozen.run(source, 'full', choices, {'response': original.model_dump(), 'model': LUNA},
                              opts, tables, shared, report, {'preparation_and_selection_seconds': perf_counter()-started})
    write_json(shared/'application_scope.json', {'editable_roles': list(masks),
               'deferred_roles': sorted(set(ROLES)-set(masks)), 'groups': opts['groups']})
    decision, _ = live_client(shared, 4000, phase)
    prompt = ('Select one eligible Minecraft material per supplied group using the publisher photo, paired '
              'surface crops and top/north texture swatches. Compare CIEDE2000, texture and architectural suitability. '
              'Photograph lighting is uncontrolled. Keep different surfaces separate. Include each supplied group '
              'exactly once with exact IDs and up to three shortlist rankings starting with the selection. Explain '
              'retentions or replacements. Geometry and voxel labels are frozen.\n')
    scores = {group: [{key: item[key] for key in ('block', 'family', 'color_score', 'texture_std_difference',
                        'family_penalty')} for item in table['shortlist']] for group, table in tables.items()}
    reference = {role: {key: item[key] for key in ('trimmed_median_rgb', 'lab', 'texture_description', 'crop_confidence',
                                                  'luma_std')} for role, item in refs.items()}
    payload = {'historical': {role: historical[role] for role in masks}, 'reference': reference, 'shortlists': scores}
    photos = [source.reference, *(shared/Path(item['crop']).name for item in refs.values()), *sheets]
    schema = material_plan_schema(tables)
    response = decision.request('palette_selection', prompt+json.dumps(payload), schema, tuple(map(image_input, photos)))
    write_json(shared/'api_summary.json', decision.usage())
    choices = frozen.validate_plan(response, tables, historical, opts)
    return frozen.run(source, 'full', choices, {'response': response.model_dump(), 'model': LUNA},
                      opts, tables, shared, report, {'preparation_and_selection_seconds': perf_counter()-started})


def collect(scene):
    matrix_path = REPORT/'experiment_matrix.json'
    matrix = load_json(matrix_path)
    selected = {row['method']: row for row in matrix if row['scene'] == scene}
    evidence = load_json(REPORT/'scene_manifest.json')[scene]
    for method, dependency, execute in (('v6', 'v5', run_v6), ('v6.1', 'v6', run_v61), ('v6.2', 'v6.1', run_v62)):
        row, parent = selected[method], selected[dependency]
        if row['status'] != 'pending':
            continue
        if parent['status'] != 'new':
            row.update(status='unavailable', reason=f'No verified scene-specific {dependency.upper()} prerequisite.')
            write_json(matrix_path, matrix)
            continue
        shared = REPORT/'shared_late'/scene/method
        row.update(status='running', shared=str(shared))
        write_json(matrix_path, matrix)
        try:
            result = execute(scene, evidence, parent['run'] if method == 'v6' else selected, shared)
            row.update(run=str(result))
            row.update(verify_run(scene, method, result, evidence['baseline_sha256'],
                                  evidence['reference_sha256'], evidence['ply_sha256']), status='new')
        except (AssertionError, KeyError, OSError, OpenAIError, RuntimeError, TypeError, ValueError) as error:
            row.update(status='failed', reason=f'{type(error).__name__}: {error}')
        write_json(matrix_path, matrix)
        print(scene, method, row['status'], row.get('reason', ''), flush=True)


def recover_missing_cache_path(scene):
    matrix_path = REPORT/'experiment_matrix.json'
    matrix = load_json(matrix_path)
    rows = {row['method']: row for row in matrix if row['scene'] == scene}
    failed = rows['v6']
    evidence = load_json(REPORT/'scene_manifest.json')[scene]
    wrong = Path(evidence['baseline'])/'conversion_report.json'
    fixed = Path(evidence['bundle'])/'conversion_report.json'
    if (failed['status'] != 'failed' or str(wrong) not in failed.get('reason', '') or not fixed.is_file()
            or Path(failed['shared']).exists()):
        raise ValueError('Only a confirmed pre-request cache-path failure is recoverable here.')
    ledger = load_json(BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN).path)
    if any(item['phase']==M22_PHASE and item['run']==f'{scene}-v6' for item in ledger['requests']):
        raise ValueError('An earlier V6 request exists. The benchmark does not resend this generation.')
    write_json(REPORT/f'{scene}_v6_preflight_failure.json', failed)
    for method in ('v6', 'v6.1', 'v6.2'):
        row = rows[method]
        row.update(status='pending')
        row.pop('reason', None)
    write_json(matrix_path, matrix)


def recover_sampling_adapter(scene):
    matrix_path = REPORT/'experiment_matrix.json'
    matrix = load_json(matrix_path)
    row = next(item for item in matrix if item['scene']==scene and item['method']=='v6.2')
    if (row['status']!='failed' or row.get('reason')!='TypeError: cannot unpack non-iterable int object'):
        raise ValueError('Only the confirmed pre-request polygon wrapper failure is recoverable here.')
    ledger = load_json(BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN).path)
    source = REPORT/'shared_late'/scene/'v6.2'
    if (source != Path(row['shared']) or not source.is_dir() or (source/'api_usage.jsonl').exists()
            or any(item['phase']==M22_PHASE and item['run']==f'{scene}-v6.2' for item in ledger['requests'])):
        raise ValueError('Sampling recovery requires a known workspace artifact and no prior request.')
    recorded = source.with_name('v6.2-preflight-polygon-failure')
    if not source.resolve().is_relative_to(REPORT.resolve()) or recorded.exists():
        raise ValueError('The original preflight result cannot be safely preserved.')
    source.rename(recorded)
    write_json(REPORT/f'{scene}_v62_preflight_failure.json', {**row, 'shared': str(recorded)})
    row.update(status='pending')
    row.pop('reason', None)
    write_json(matrix_path, matrix)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--scene', choices=tuple(SCENES)[1:])
    cli.add_argument('--live', action='store_true')
    cli.add_argument('--recover-cache-path', action='store_true')
    cli.add_argument('--recover-sampling', action='store_true')
    args = cli.parse_args()
    preflight()
    if args.scene:
        if not args.live:
            cli.error('--scene requires --live after budget authorization')
        if args.recover_cache_path:
            recover_missing_cache_path(args.scene)
        if args.recover_sampling:
            recover_sampling_adapter(args.scene)
        collect(args.scene)

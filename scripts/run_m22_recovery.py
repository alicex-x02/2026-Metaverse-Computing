"""Run the two bounded M-22.1 recoveries against the preserved M-22 snapshots."""

import argparse
from json import dumps
from pathlib import Path
from time import perf_counter

import yaml

from scripts.m22_audit import REPORT as ORIGINAL
from scripts.m22_audit import verify_run
from scripts.m22_late import run_v62
from src.agents.openai_client import GenerationBudget, load_settings
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import M22_RECOVERY, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import read_yaml
from src.experiments.runner import plan_run, run_once

REPORT = Path('outputs/reports/m22-1-recovery')
TARGETS = (('spandet-kirke', 'v6.2'), ('house-low-density', 'v2'))


def seal(matrix):
    hashes = {}
    for row in matrix:
        if row['status'] not in {'reused', 'new'}:
            continue
        folder = Path(row['run'])
        for name, verified in (('block_data.npz', row['sha256']), ('building.schem', row['schematic_sha256']),
                               ('run_config.json', row['config_sha256'])):
            path = folder/name
            if sha256_file(path) != verified:
                raise ValueError(f'Archived M-22 artifact changed: {path}')
            hashes[str(path)] = verified
    if len(hashes) != 43*3:
        raise ValueError('Expected exactly 43 signed original conditions.')
    return hashes


def inputs():
    original = load_json(ORIGINAL/'experiment_matrix.json')
    scenes = load_json(ORIGINAL/'scene_manifest.json')
    failed = [row for row in original if row['status']=='failed']
    if {(row['scene'],row['method']) for row in failed} != set(TARGETS):
        raise ValueError('Recovery is restricted to the two original failed rows.')
    ledger = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
    budget = ledger.summary(load_json(ledger.path))
    if budget['unknown_or_in_progress_pairs'] or budget['working_remaining_usd'] <= 0:
        raise ValueError('Recovery requires a settled persistent ledger with remaining working budget.')
    return original, scenes, failed, ledger, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    original, scenes, failed, ledger, budget = inputs()
    before = seal(original)
    price = load_settings().prices['gpt-6-luna']
    estimate = GenerationBudget(14000, .05)
    upper = {'spandet_palette': estimate.estimate(price, 14000, 4000),
             'house_perception': estimate.estimate(price, 14000, 5600),
             'house_planning_and_three_critics': 4*estimate.estimate(price, 14000, 2800)}
    if sum(upper.values()) > min(.05, budget['working_remaining_usd']):
        raise ValueError('The planned recovery does not fit the authorized upper budget.')
    print({'upper_usd': upper, 'preserved_conditions': len(before)//3}, flush=True)
    if not args.live:
        return
    REPORT.mkdir(parents=True, exist_ok=False)
    write_json(REPORT/'original_failure_records.json', failed)
    cfg = read_yaml(Path('configs/experiments/llm_v2.yml'))
    cfg.update(gaussian_config='configs/gaussian_architecture_m13.yml', live_budget_phase=M22_RECOVERY)
    path = REPORT/'house-v2.yml'
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    write_json(REPORT/'recovery_configuration_diff.json', {
        'spandet-kirke': {'previous_schema': 'open string', 'recovery_schema': 'scene-scoped group enum',
                          'payload': 'eligible groups only', 'eligible_ids': 'original shortlisted IDs and validator'},
        'house-low-density': {'perception_max_output_tokens': [2800,5600], 'other_max_output_tokens': 2800,
                             'original_method': str(ORIGINAL/'configs/v2.yml'), 'recovery_method': str(path),
                             'editing_policy': 'configs/agents/v2/editing_policy.yml'}})
    write_json(REPORT/'recovery_manifest.json', {'before': budget, 'upper_usd': upper,
               'original_matrix_sha256': sha256_file(ORIGINAL/'experiment_matrix.json'), 'targets': TARGETS})
    matrix = [dict(row) for row in original]
    results, timings = [], {}
    for scene, method in TARGETS:
        evidence = scenes[scene]
        scene_rows = {row['method']: row for row in matrix if row['scene']==scene}
        old = dict(scene_rows[method])
        result = {**old, 'original_failure': old}
        started = perf_counter()
        print(f'{scene} {method}: recovery started', flush=True)
        try:
            if method == 'v6.2':
                shared = REPORT/scene/method
                result['shared'] = str(shared)
                run = run_v62(scene, evidence, scene_rows, shared, cached=Path(old['shared']),
                              phase=M22_RECOVERY, report=REPORT)
            else:
                plan = plan_run(scene, 'llm', 64, 'cpu', model='gpt_a', config_path=path, live_opt_in=True,
                                budget_phase=M22_RECOVERY)
                trial = run_once(plan, (REPORT/'runs').resolve(), run_name='m22-1-v2')
                run = Path(trial['run_dir'])
                result['run'] = str(run)
                if trial['status'] != 'completed':
                    raise ValueError('; '.join(trial['requirements']))
            signed = verify_run(scene, method, run, evidence['baseline_sha256'], evidence['reference_sha256'],
                                evidence['ply_sha256'])
            result.update(signed, status='new', recovered=True)
            result.pop('reason', None)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            result.update(status='failed', reason=f'{type(error).__name__}: {error}')
        timings[scene] = perf_counter()-started
        scene_rows[method].clear()
        scene_rows[method].update(result)
        results.append(result)
        write_json(REPORT/'recovery_results.json', results)
        write_json(REPORT/'updated_experiment_matrix.json', matrix)
        print(f'{scene} {method}: {result["status"]} {result.get("reason", "")}', flush=True)
        snapshot = ledger.summary(load_json(ledger.path))
        if snapshot['unknown_or_in_progress_pairs'] or 'Campaign budget blocked' in result.get('reason', ''):
            break
    if before != seal(original):
        raise ValueError('An original M-22 artifact changed during the recovery.')
    ledger_data = load_json(ledger.path)
    usage = [row for row in ledger_data['requests'] if row['phase']==M22_RECOVERY]
    (REPORT/'api_usage.jsonl').write_text(''.join(dumps(item)+'\n' for item in usage), encoding='utf-8')
    write_json(REPORT/'runtime_report.json', timings)
    write_json(REPORT/'budget_after.json', ledger.summary(ledger_data))
    write_json(REPORT/'artifact_hashes.json', {'preserved': before, 'recovery': {
        str(Path(r['run'])/name): sha256_file(Path(r['run'])/name) for r in results if r.get('recovered')
        for name in ('block_data.npz','building.schem','run_config.json')}})


if __name__ == '__main__':
    main()

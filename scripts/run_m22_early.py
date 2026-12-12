"""Run the verified scene-sized M-22 batches with the existing V1–V5 implementations."""

import argparse
from pathlib import Path

import yaml

from scripts.m22_audit import REPORT, SCENES, verify_run
from scripts.m22_late import collect as run_late
from scripts.m22_late import preflight as late_preflight
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import M22_PHASE, PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import read_yaml
from src.experiments.runner import plan_run, run_once

VERSIONS = {'v1': 'llm', 'v2': 'llm_v2', 'v4': 'llm_v4', 'v5': 'llm_v5'}


def setup():
    local = REPORT/'configs'
    local.mkdir(exist_ok=True)
    for method, existing in VERSIONS.items():
        base = read_yaml(Path('configs/experiments')/f'{existing}.yml')
        base.update(gaussian_config='configs/gaussian_architecture_m13.yml', model='gpt_a', live_budget_phase=M22_PHASE)
        (local/f'{method}.yml').write_text(yaml.safe_dump(base), encoding='utf-8')


def collect(scene, live):
    matrix_path = REPORT/'experiment_matrix.json'
    matrix = load_json(matrix_path)
    evidence = load_json(REPORT/'scene_manifest.json')[scene]
    if sha256_file(Path(evidence['reference'])) != evidence['reference_sha256']:
        raise ValueError('Publisher reference changed since preflight.')
    existing = {row['method']: row for row in matrix if row['scene'] == scene}
    work = REPORT/'runs'
    if not live:
        return [{'scene': scene, 'method': method, **plan_run(scene, 'llm', 64, 'cpu', model='gpt_a',
                 config_path=REPORT/'configs'/f'{method}.yml', live_opt_in=True, budget_phase=M22_PHASE).cost_preflight()}
                for method in VERSIONS if existing[method]['status'] == 'pending']
    for method in VERSIONS:
        row = existing[method]
        if row['status'] != 'pending':
            continue
        if method == 'v5' and existing['v4']['status'] not in {'new', 'reused'}:
            row.update(status='unavailable', reason='Scene-specific V4 perception was unavailable.')
            write_json(matrix_path, matrix)
            continue
        plan = plan_run(scene, 'llm', 64, 'cpu', model='gpt_a', config_path=REPORT/'configs'/f'{method}.yml',
                        live_opt_in=True, budget_phase=M22_PHASE)
        preflight = plan.cost_preflight()
        ledger = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
        snap = ledger.summary(load_json(ledger.path))
        if snap['unknown_or_in_progress_pairs'] or preflight['reservation_per_pair_usd'] > min(
                snap['working_remaining_usd'], 1-snap['by_phase'][M22_PHASE]):
            raise ValueError('Remaining M-22 budget cannot safely reserve the next request.')
        print(scene, method, 'started', flush=True)
        row.update(status='running')
        write_json(matrix_path, matrix)
        result = run_once(plan, work.resolve(), run_name=f'm22-{method}')
        if result['status'] == 'completed':
            try:
                actual = verify_run(scene, method, Path(result['run_dir']), evidence['baseline_sha256'],
                                    evidence['reference_sha256'], evidence['ply_sha256'])
                row.update(actual, status='new')
            except (KeyError, OSError, ValueError) as error:
                row.update(status='failed', reason=str(error), run=result['run_dir'])
        else:
            row.update(status='failed', reason='; '.join(result['requirements']), run=result['run_dir'])
        write_json(matrix_path, matrix)
        print(scene, method, row['status'], row.get('reason', ''), flush=True)
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--scene', choices=tuple(SCENES)[1:])
    args = parser.parse_args()
    setup()
    if not args.live:
        if (REPORT/'dry_run.json').is_file():
            estimate = load_json(REPORT/'dry_run.json')
            print(f"Preserved preflight records for {len(estimate['conditions'])} planned paid starts.")
            return
        estimates = [item for scene in tuple(SCENES)[1:] for item in collect(scene, False)]
        write_json(REPORT/'dry_run.json', {'conditions': estimates,
                   'early_stage_upper_usd': sum(row['raw_maximum_for_current_flow_usd'] for row in estimates)})
        print(f'{len(estimates)} paid method starts planned before any late-stage decisions.')
    else:
        if not args.scene or not (REPORT/'dry_run.json').is_file():
            parser.error('--live requires one audited scene and the completed dry run')
        late_preflight()
        collect(args.scene, True)
        run_late(args.scene)


if __name__ == '__main__':
    main()

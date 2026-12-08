"""Deploy audited R64 and R128 Seem Kirke conditions beside the M-20 exhibition."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.deploy_m20 import camera, command_for, export, identity, load_player_chunks
from scripts.deploy_minecraft import deployment_lock
from scripts.study_m21_geometry import BASE, M20, REPORT, checked
from scripts.verify_m20_saved import inspect_save
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.minecraft.deployment import deploy, layout, open_exhibition, verify
from src.minecraft.live import Minecraft

OUT = REPORT/'minecraft'
WORLD_NAME = 'Reality2Craft Experimen'
ROWS = [['baseline-r64', 'baseline-r128'], ['v62-r64', 'v62-r128']]


def disjoint(first, second, gap):
    return any(first[1][n]+gap < second[0][n] or second[1][n]+gap < first[0][n] for n in (0,1))


def plan_gallery(old, sources):
    gallery = {}
    for condition, source in sources.items():
        data = checked(source)
        name, res = condition.split('-')
        gallery[condition] = {'condition': condition, 'source': str(source/'block_data.npz'),
                              'source_sha256': sha256_file(source/'block_data.npz'), 'resolution': int(res[1:]),
                              'schematic_sha256': sha256_file(source/'building.schem'),
                              'method': 'baseline' if name == 'baseline' else 'llm', 'sam': False,
                              'model': 'gpt-6-luna' if name == 'v62' else None,
                              'agent_version': 'v6.2' if name == 'v62' else None,
                              'label_lines': ['BASELINE' if name == 'baseline' else 'AGENT V6.2 FULL',
                                              res.upper(), f'{len(data.coordinates):,} blocks', 'Canonical shape']}
    rows = [[name for name in row if name in gallery] for row in ROWS]
    x = old['bounds_xz'][1][0]+126
    config = {'scene': 'demo-building', 'resolution': None, 'rows': rows, 'origin': [x,0],
              'spacing': 36, 'aisle': 36, 'max_blocks': 100_000}
    plan = layout(config, verified_catalog=gallery)
    plan['bounds_xz'][0][1] = -16
    if not disjoint(old['bounds_xz'], plan['bounds_xz'], 64):
        raise ValueError('M-21 gallery does not clear M-20 by 64 blocks.')
    return plan


def poses(plan):
    by_name = {slot['condition']: slot for slot in plan['slots']}
    (x0,z0), (x1,z1) = plan['bounds_xz']
    y = plan['ground_y']
    center_x, center_z = (x0+x1)/2, (z0+z1)/2
    result = {'overview': camera((center_x, y+164, center_z-20), (center_x, y+24, center_z)),
              'actual-scale': camera((center_x-12, y+119, z0-83), (center_x, y+33, z0+30))}
    if 'v62-r64' in by_name:
        result['agent-actual-scale'] = camera((center_x-12, y+119, z1+83), (center_x, y+33, z1-31))
    for name, slot in by_name.items():
        x,y,z = slot['origin']
        w,h,d = slot['size']
        result[name] = camera((x+w*1.16, y+h*1.16, z-w*.48), (x+w/2, y+h*.46, z+d/2))
        result[f'{name}-facade'] = camera((x+w*.55, y+h*.32, z-min(w*.65, 26)), (x+w*.55, y+h*.21, z+d/2))
    if high := by_name.get('v62-r128'):
        x,y,z = high['origin']
        w,h,d = high['size']
        with np.load(Path(high['source']).parent/'revised_component_masks.npz', allow_pickle=False) as archive:
            for label, role in (('roof', 'main_roof'), ('spire', 'raised_roof')):
                points = np.argwhere(archive[role])
                if len(points):
                    point = np.median(points, axis=0)+[x,y,z]
                    result[label] = camera((x+w+10.5, min(299, point[1]+h*.35), z-w*.20), point)
                elif label == 'spire':
                    observed = checked(Path(high['source']).parent).coordinates
                    upper = observed[observed[:,1] >= h*.86]
                    point = np.median(upper, axis=0)+[x,y,z]
                    result['spire-unresolved'] = camera((x+w+10.5, min(299, point[1]+h*.25), z-w*.20), point)
    if any(all(start <= pos < start+size for pos,start,size in zip(pose[:3], slot['origin'], slot['size'], strict=True))
           for pose in result.values() for slot in plan['slots']):
        raise ValueError('A gallery camera intersects a building bounding box.')
    return result


def sources_from_study(old):
    index = REPORT/'agent_v62_r128/stage_index.json'
    old_slot = next(slot for slot in old['slots'] if slot['condition'] == 'v62-full')
    result = {'baseline-r64': BASE/'resolution_64', 'baseline-r128': BASE/'resolution_128',
              'v62-r64': Path(old_slot['source']).parent}
    if index.is_file() and (new := load_json(index).get('v62')):
        result['v62-r128'] = Path(new)
    expected = load_json(REPORT/'input_provenance.json')['archive']
    for name, digest in (('baseline-r64', expected['64']['hashes']['block_data.npz']),
                         ('baseline-r128', expected['128']['hashes']['block_data.npz']),
                         ('v62-r64', old_slot['source_sha256'])):
        if sha256_file(result[name]/'block_data.npz') != digest:
            raise ValueError(f'{name} differs from the audited experiment.')
    if 'v62-r128' in result:
        new = result['v62-r128']
        metrics = load_json(new/'metrics.json')
        if not metrics['coordinates_equal'] or sha256_file(new/'block_data.npz') != metrics['final_block_data_sha256']:
            raise ValueError('R128 V6.2 failed publication validation.')
    return result


def live(args, old, plan, manifest):
    start = perf_counter()
    active = identity(args.saves, WORLD_NAME)
    world = Minecraft.connect()
    if active != old['world'] or world.version != old['version']:
        raise ValueError('M-20 approved world and Minecraft interface must both match.')
    anchor = (old['anchor'][0], old['ground_y'], old['anchor'][1])

    def guard():
        if identity(args.saves, WORLD_NAME) != active or (world.sign_text(anchor) or [''])[0] != old['world_marker']:
            raise ValueError('The approved world and M-20 marker must remain active.')

    guard()
    with deployment_lock(OUT/'.deployment.lock'):
        px,pz = plan['anchor']
        first_air = int(world.height(px, pz, 1, 1)[0,0])
        if manifest.is_file():
            first_air = load_json(manifest)['ground_y']
        load_player_chunks(world, px+.5, first_air, pz-5.5, (px,first_air,pz))
        plan.update(world=active)
        plan = open_exhibition(world, plan, manifest)
        plan['cameras'] = poses(plan)
        write_json(manifest, plan)
        results = {}
        for slot in plan['slots']:
            guard()
            x,y,z = slot['origin']
            load_player_chunks(world, x+slot['size'][0]/2+.5, y, z-7.5, (x,y,z))
            validate = deploy(world, plan, slot, manifest, 768)
            results[slot['condition']] = {**slot, 'validation': validate}
        for slot in plan['slots']:
            results[slot['condition']]['validation'] = verify(world, slot)
            if not results[slot['condition']]['validation']['verified']:
                raise RuntimeError('Final live verification failed.')
        write_json(manifest, plan)
        export(plan, results, OUT, {'seconds': perf_counter()-start, 'host': world.host,
               'world_version': world.version, 'http_write_failures': sum(len(r['transfer']['write_errors']) for r in results.values())})
        world.command(command_for(plan['cameras']['overview'], '@p').lstrip('/'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--saves', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true')
    mode.add_argument('--verify-saved', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    old = load_json(M20)
    manifest = OUT/'deployment_manifest.json'
    if args.verify_saved:
        result, previous = inspect_save(load_json(manifest)), inspect_save(old)
        write_json(OUT/'saved_world_validation.json', result)
        write_json(OUT/'preserved_m20_saved_validation.json', previous)
        if not all(item['verified'] for report in (result, previous) for item in report['conditions'].values()):
            raise RuntimeError('Saved world verification failed.')
        print({name: row['occupied'] for name,row in result['conditions'].items()})
        return
    sources = sources_from_study(old)
    plan = plan_gallery(old, sources)
    if args.live:
        if args.saves is None:
            parser.error('--live requires --saves')
        if len(sources) != 4:
            parser.error('The R128 V6.2 artifact must finish before deploying the paired gallery.')
        live(args, old, plan, manifest)
    else:
        plan.update(ground_y=old['ground_y'])
        for slot in plan['slots']:
            slot['origin'] = [slot['xz'][0], old['ground_y'], slot['xz'][1]]
        write_json(OUT/'planned_layout.json', plan)
        (OUT/'teleport_commands.txt').write_text(''.join(f'{name}\n{command_for(pose)}\n' for name,pose in poses(plan).items()), encoding='utf-8')


if __name__ == '__main__':
    main()

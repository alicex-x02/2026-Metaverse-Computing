"""Place hash-verified R64 candidates in independent, resumable M-22 galleries."""

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.deploy_m20 import camera, command_for, identity, load_player_chunks
from scripts.deploy_m21 import disjoint
from scripts.deploy_minecraft import deployment_lock
from scripts.m22_audit import REPORT, SCENES
from scripts.study_m21_geometry import M20, checked
from scripts.verify_m20_saved import inspect_save
from src.agents.grounding.canonicalization_v6 import local_states
from src.experiments.artifacts import load_json, object_hash, sha256_file, write_json
from src.minecraft.deployment import deploy, layout, open_exhibition
from src.minecraft.live import Minecraft

GALLERY = REPORT/'minecraft'
M21 = Path('outputs/reports/m21-resolution-study/minecraft/deployment_manifest.json')
OK = {'new', 'reused'}
SCENE_SIGN = {'demo-building': 'Seem Kirke', 'spandet-kirke': 'Spandet Kirke', 'museum-school-house': 'Museum House',
              'house-low-density': 'House Low Density', 'exterior-capture-house': 'Exterior 001'}


def candidates(scene, rows):
    by_method = {row['method']: row for row in rows if row['scene'] == scene and row['status'] in OK}
    distinct, signatures = {}, {}
    for method, row in by_method.items():
        folder = Path(row['run'])
        if sha256_file(folder/'block_data.npz') != row['sha256'] or sha256_file(folder/'building.schem') != row['schematic_sha256']:
            raise ValueError(f'Deployment artifact seal changed for {scene} {method}.')
        states = local_states(checked(folder))
        fingerprint = object_hash(sorted((point, state) for point,state in states.items()))
        if fingerprint in signatures:
            distinct[signatures[fingerprint]]['methods'].append(method)
            continue
        signatures[fingerprint] = method
        distinct[method] = {'condition': method, 'methods': [method], 'payload_sha256': fingerprint,
                            'source': str(folder/'block_data.npz'), 'source_sha256': row['sha256'],
                            'method': 'baseline' if method == 'baseline' else 'llm',
                            'agent_version': None if method == 'baseline' else method, 'model': row.get('model'), 'sam': False}
    for item in distinct.values():
        item['label_lines'] = [SCENE_SIGN[scene], ' / '.join(name.upper() for name in item['methods'])[:23],
                               'R64 · M-22', 'Luna' if item['model'] else 'Archived baseline']
    return distinct


def layouts(matrix, previous):
    right = max(plan['bounds_xz'][1][0] for plan in previous)
    occupied = [plan['bounds_xz'] for plan in previous]
    for scene_index, scene in enumerate(SCENES):
        catalog = candidates(scene, matrix)
        fixed = {int(path.parent.name.rsplit('-', 1)[-1]): load_json(path)
                 for path in GALLERY.glob(f'{scene}-gallery-*/deployment_manifest.json')}
        groups = {key: [slot['condition'] for slot in plan['slots']] for key,plan in fixed.items()}
        # Preserve published gallery addresses and add new distinct payloads to free pads.
        first = ['baseline', *(['v3'] if 'v3' in catalog else [])]
        groups.setdefault(0, first)
        placed = {item for names in groups.values() for item in names}
        extra = [key for key in catalog if key not in placed]
        offset = max(groups)+1
        groups.update({offset+i//2: extra[i:i+2] for i in range(0, len(extra), 2)})
        for group, names in sorted(groups.items()):
            key = f'{scene}-gallery-{group}'
            if group in fixed:
                plan = fixed[group]
                if not all(slot['source_sha256'] == catalog.get(slot['condition'], {}).get('source_sha256')
                           for slot in plan['slots']):
                    raise ValueError(f'Existing gallery {key} has a different payload. Its world remains preserved.')
                for slot in plan['slots']:
                    slot['methods'] = catalog[slot['condition']]['methods']
            else:
                plan = layout({'scene': scene, 'resolution': 64, 'rows': [names], 'max_blocks': 150_000,
                               'spacing': 52, 'aisle': 44, 'origin': [right+130+group*250, scene_index*250]},
                              verified_catalog=catalog)
                plan['display_name'] = SCENE_SIGN[scene]
            if not all(disjoint(plan['bounds_xz'], bounds, 55) for bounds in occupied):
                raise ValueError('M-22 plans overlap a previous exhibition or another M-22 gallery.')
            occupied.append(plan['bounds_xz'])
            yield key, plan


def poses(plan):
    y = plan['ground_y']
    (x0,z0), (x1,z1) = plan['bounds_xz']
    midx, midz = (x0+x1)/2, (z0+z1)/2
    result = {'overview': camera((midx, y+110, z0-77), (midx, y+22, midz))}
    details = {}
    for slot in plan['slots']:
        x, y, z = slot['origin']
        w, h, d = slot['size']
        center = (x+w/2, y+h/2, z+d/2)
        radius = max(60, max(w,d)+22)
        height = y+max(68, h+22)
        target = (center[0], y+h*.46, center[2])
        position = (center[0]+radius*.58, height, center[2]-radius*.81)
        pose = camera(position, target)
        name = slot['condition']
        result[name] = pose
        result[f'{name}-facade'] = camera((center[0], y+28, center[2]-radius), target)
        details[name] = {'center': center, 'bounds': [[x,y,z], [x+w-1,y+h-1,z+d-1]],
                         'orbit_radius': radius, 'orbit_y': height, 'target': target, 'pose': pose,
                         'yaw': pose[3], 'pitch': pose[4], 'condition_aliases': slot['methods'],
                         'obstructions': 'Use the high orbit above the R64 footprint. Other gallery structures may occlude low views.'}
    return result, details


def place(world, approved, plan, manifest):
    save = Path(approved['world']['save_folder'])
    anchor = (approved['anchor'][0], approved['ground_y'], approved['anchor'][1])

    def guard():
        if (identity(save.parent, approved['world']['name']) != approved['world'] or world.version != approved['version']
                or (world.sign_text(anchor) or [''])[0] != approved['world_marker']):
            raise ValueError('The verified M-20 world and marker must remain active.')

    if identity(save.parent, approved['world']['name']) != approved['world']:
        raise ValueError('The dedicated exhibition world is not the active save.')
    load_player_chunks(world, anchor[0]+.5, anchor[1]+20, anchor[2]+.5, anchor)
    guard()
    (x0,z0), (x1,z1) = plan['bounds_xz']
    ground = approved['ground_y']
    load_player_chunks(world, (x0+x1)/2, ground+35, (z0+z1)/2, (x0,ground,z0))
    plan['world'] = approved['world']
    active = open_exhibition(world, plan, manifest)
    active['cameras'], active['video_cameras'] = poses(active)
    write_json(manifest, active)
    for slot in active['slots']:
        # Read the established marker immediately beside the active staging chunks.
        px, pz = active['anchor']
        if (world.sign_text((px, ground, pz)) or [''])[0] != active['world_marker']:
            raise ValueError('M-22 gallery marker is missing.')
        x,y,z = slot['origin']
        load_player_chunks(world, x+slot['size'][0]/2+.5, y+30, z-6, (x,y,z))
        result = deploy(world, active, slot, manifest, 768)
        if not result['verified']:
            raise RuntimeError(f'{slot["condition"]} failed live world validation.')
    world.command(command_for(active['cameras']['overview'], '@p').lstrip('/'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--verify-saved', action='store_true')
    parser.add_argument('--scene', choices=tuple(SCENES))
    parser.add_argument('--gallery', type=int, default=0)
    args = parser.parse_args()
    previous = [load_json(M20), load_json(M21)]
    matrix = load_json(REPORT/'experiment_matrix.json')
    GALLERY.mkdir(exist_ok=True)
    manifests = [*layouts(matrix, previous)]
    if args.live:
        if not args.scene:
            parser.error('--live requires one scene')
        requested = f'{args.scene}-gallery-{args.gallery}'
        plan = dict(manifests)[requested]
        with deployment_lock(GALLERY/'.deployment.lock'):
            place(Minecraft.connect(), previous[0], plan, GALLERY/requested/'deployment_manifest.json')
        manifests = [*layouts(matrix, previous)]
    if args.verify_saved:
        documents = {f'm{num}': inspect_save(plan) for num,plan in zip((20, 21), previous, strict=True)}
        for name, plan in manifests:
            if plan.get('world') and all(slot['status']=='verified' for slot in plan['slots']):
                documents[name] = inspect_save(plan)
        write_json(GALLERY/'saved_world_validation.json', documents)
        if not all(row['verified'] for doc in documents.values() for row in doc['conditions'].values()):
            raise RuntimeError('At least one world-save verification did not match its source.')
    summary, video = defaultdict(dict), {}
    for name, plan in manifests:
        for slot in plan['slots']:
            if 'origin' not in slot:
                slot['origin'] = [slot['xz'][0], previous[0]['ground_y'], slot['xz'][1]]
        plan.setdefault('ground_y', previous[0]['ground_y'])
        cameras, details = poses(plan)
        (GALLERY/name).mkdir(exist_ok=True)
        write_json(GALLERY/name/'planned_layout.json', {**plan, 'cameras': cameras})
        video[name] = details
        for slot in plan['slots']:
            for alias in slot['methods']:
                summary[plan['scene']][alias] = {'gallery': name, 'slot': slot['slot'],
                    'shared_with': [key for key in slot['methods'] if key != alias], 'bounds_xz': plan['bounds_xz'],
                    'status': slot.get('status', 'offline plan'), 'payload_sha256': slot['payload_sha256']}
    saved_path = GALLERY/'saved_world_validation.json'
    prior_readback = load_json(saved_path) if saved_path.is_file() else {}
    for method, item in summary['demo-building'].items():
        row = next(entry for entry in matrix if entry['scene']=='demo-building' and entry['method']==method)
        for stage, prior in zip(('m20', 'm21'), previous, strict=True):
            matches = [slot['condition'] for slot in prior['slots'] if slot['source_sha256']==row['sha256']
                       and prior_readback.get(stage, {}).get('conditions', {}).get(slot['condition'], {}).get('verified')]
            if matches:
                item.setdefault('previous_saved_exhibits', {})[stage] = matches
    write_json(REPORT/'deployment_index.json', summary)
    write_json(REPORT/'video_camera_manifest.json', video)


if __name__ == '__main__':
    main()

"""Audit archived Seem Kirke inputs and measure the CPU resolution comparison."""

import csv
from argparse import ArgumentParser, Namespace
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from scripts.inspect_gaussian_input import load_input
from src.agents.grounding.candidate_regions import opening_candidates
from src.agents.grounding.canonicalization_v6 import local_states
from src.agents.grounding.semantic_v4 import opening_hypothesis
from src.agents.observation.registered_v5 import Observer
from src.experiments.artifacts import load_json, sha256_file, write_json
from src.experiments.budget import PILOT_CAMPAIGN, BudgetLedger
from src.experiments.registry import read_yaml
from src.geometry.block_observation import BlockGeometry
from src.geometry.editing_preview import VIEWS, montage, render_sections, render_view
from src.geometry.gaussian_preprocessing import point_selection, resolve_orientation
from src.geometry.gaussian_voxelization import cpu_voxelize
from src.geometry.spatial_scale import SpatialScale
from src.minecraft.block_data import BlockData, read_schematic
from src.minecraft.interior import virtual_interior_mask

REPORT = Path('outputs/reports/m21-resolution-study')
BASE = Path('outputs/gaussian_conversion/demo-building')
SOURCE = Path('data/reconstruction/incoming/demo-building')
M20 = Path('outputs/reports/minecraft-live-deployment/deployment_manifest.json')
CONFIG = Path('configs/m21_resolution_study.yml')
FACE = ndi.generate_binary_structure(3, 1)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def volume(data):
    occupied = np.zeros(data.dimensions, dtype=bool)
    occupied[tuple(data.coordinates.T)] = True
    return occupied


def common_cells(data, transform, target):
    source_to_target = np.asarray(target['raw_to_grid']) @ np.asarray(transform['grid_to_raw'])
    points = (data.coordinates + .5) @ source_to_target[:3, :3].T + source_to_target[:3, 3]
    cells = np.floor(points).astype(int)
    output = np.zeros(tuple(target['dimensions']), dtype=bool)
    if np.any(cells < 0) or np.any(cells >= output.shape):
        raise ValueError('A resolution map falls outside the common grid.')
    output[tuple(cells.T)] = True
    return output


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def air_partition(mask):
    padded = np.pad(~mask, 1, constant_values=True)
    seed = np.zeros_like(padded)
    seed[0, 0, 0] = True
    exterior = ndi.binary_propagation(seed, mask=padded, structure=FACE)[1:-1, 1:-1, 1:-1]
    return exterior, ~mask & ~exterior


def geometry(data, common, pitch):
    mask = volume(data)
    labels, count = ndi.label(mask, FACE)
    sizes = np.bincount(labels.ravel())[1:]
    isolated = int((sizes == 1).sum())
    shell = mask & ~ndi.binary_erosion(mask, FACE)
    exterior, enclosed = air_partition(mask)
    walk = np.zeros_like(mask)
    walk[:, 1:-1, :] = mask[:, :-2, :] & ~mask[:, 1:-1, :] & ~mask[:, 2:, :]
    raw_gaps = 0
    areas = []
    for axis in range(3):
        side = common.any(axis=axis)
        raw_gaps += int((ndi.binary_fill_holes(side) & ~side).sum())
        areas.append(int(side.sum()))
    return {'dimensions_xyz': 'x'.join(map(str, data.dimensions)), 'occupied': len(data.coordinates),
            'pitch_relative_units': pitch, 'bbox_occupancy_ratio': float(mask.mean()),
            'face_connected_components': count, 'largest_component_ratio': float(sizes.max()/sizes.sum()),
            'isolated': isolated, 'isolated_ratio': isolated/int(sizes.sum()),
            'surface_ratio': float(shell.sum()/mask.sum()), 'common_grid_occupied': int(common.sum()),
            'common_grid_footprint_xz': areas[1], 'common_grid_facades_yz_xy': str([areas[0], areas[2]]),
            'common_grid_enclosed_silhouette_gaps_across_three_projections': raw_gaps,
            'exterior_connected_air': int(exterior.sum()), 'enclosed_air': int(enclosed.sum()),
            'enclosed_air_relative_volume': float(enclosed.sum()*pitch**3),
            'two_block_clearance_with_floor': int(walk.sum()), 'enclosed_two_block_clearance': int((walk & enclosed).sum()),
            'exterior_connected_floor_clearance': int((walk & exterior).sum())}


def checked(path):
    data = BlockData.load_npz(path/'block_data.npz')
    schematic = read_schematic(path/'building.schem')
    if (data.dimensions, data.offset, local_states(data)) != (schematic.dimensions, schematic.offset, local_states(schematic)):
        raise ValueError(f'NPZ and schematic disagree: {path}')
    return data


def audit():
    (REPORT/'manifests').mkdir(parents=True, exist_ok=True)
    study = read_yaml(CONFIG)
    historical = load_json(M20)
    pinned = {s['condition']: s for s in historical['slots']}
    ply = sha256_file(SOURCE/'point_cloud.ply')
    reference = sha256_file(SOURCE/'reference_images/seem_reference.webp')
    meta = load_json(SOURCE/'manifest.json')
    transforms, reports, rows, common, data, records = {}, {}, [], {}, {}, {}
    for res in study['resolutions']:
        path = BASE/f'resolution_{res}'
        archive = reports[res] = load_json(path/'conversion_report.json')
        tx = transforms[res] = load_json(path/'coordinate_transform.json')
        fresh = REPORT/'geometry_diagnostics'/f'replay_r{res}'
        original = data[res] = checked(path)
        replay = checked(fresh)
        source_hashes = [load_json(p/'provenance.json')['input_ply_sha256'] for p in (path, fresh)]
        if (source_hashes != [ply, ply] or meta['local_ply_sha256'] != ply
                or tx != load_json(fresh/'coordinate_transform.json') or local_states(original) != local_states(replay)):
            raise ValueError(f'R{res} CPU replay did not reproduce the archive.')
        digest = sha256_file(path/'block_data.npz')
        if res == 64 and digest != pinned['baseline']['source_sha256']:
            raise ValueError('The R64 archive differs from canonical M-20.')
        common[res] = common_cells(original, tx, transforms[64])
        stats = geometry(original, common[res], tx['voxel_pitch'])
        rows.append({'condition': f'baseline_r{res}', 'resolution': res, **stats})
        records[str(res)] = {'folder': str(path), 'hashes': {name: sha256_file(path/name) for name in
            ('block_data.npz', 'building.schem', 'conversion_report.json', 'coordinate_transform.json', 'voxel_data.npz')},
            'transform': tx, 'preprocessing': archive['preprocessing'], 'backend': archive['backend'],
            'palette': archive['palette'], 'cpu_replay_exact_states': True,
            'replay_report_seconds': load_json(fresh/'conversion_report.json')['seconds']}
    if any(reports[64][key] != reports[128][key] for key in ('backend', 'preprocessing', 'palette', 'fallback_block')):
        raise ValueError('Historical baselines differ in more than resolution.')
    if (transforms[64]['oriented_origin'] != transforms[128]['oriented_origin']
            or transforms[64]['up_axis'] != transforms[128]['up_axis']
            or not np.isclose(transforms[64]['voxel_pitch'], 2*transforms[128]['voxel_pitch'])):
        raise ValueError('Historical grids do not share their physical frame.')
    old = Path(pinned['v62-full']['source']).parent
    checked(old)
    if sha256_file(old/'block_data.npz') != pinned['v62-full']['source_sha256']:
        raise ValueError('The archived V6.2 Full differs from M-20.')
    if sha256_file(SOURCE/'reference_images/seem_reference.webp') != load_json(old/'reference_appearance.json')['reference_sha256']:
        raise ValueError('The archive used a different reference image.')
    table(REPORT/'metrics/geometry_baselines.csv', rows)
    thresholds = study['geometry_gate']
    gate = {'ready': bool(rows[1]['largest_component_ratio'] >= thresholds['largest_component_ratio_min']
                          and rows[1]['isolated_ratio'] < thresholds['isolated_ratio_max']
                          and all(iou(common[64].any(axis=i), common[128].any(axis=i)) >= thresholds['silhouette_iou_min_per_axis']
                                  for i in range(3)) and reports[128]['backend'] == study['voxelization_backend']),
            'thresholds': thresholds,
            'comparison_grid': 'original R64 edges in the common raw-scene frame',
            'common_occupancy_iou': iou(common[64], common[128]),
            'silhouette_iou_yz_xz_xy': [iou(common[64].any(axis=i), common[128].any(axis=i)) for i in range(3)],
            'ground_truth': None, 'r128_block_sha256': records['128']['hashes']['block_data.npz']}
    write_json(REPORT/'geometry_diagnostics/quality_gate.json', gate)
    write_json(REPORT/'input_provenance.json', {'ply_sha256': ply, 'reference_sha256': reference,
               'publisher': meta['source_page'], 'license': meta['source_license'], 'camera_pose': None,
               'reference_mesh': None, 'archive': records, 'v62_r64': pinned['v62-full']})
    budget_snapshot = REPORT/'manifests/starting_budget.json'
    if not budget_snapshot.exists():
        budget = BudgetLedger(Path('outputs/budget')/PILOT_CAMPAIGN)
        write_json(budget_snapshot, {**BudgetLedger.summary(load_json(budget.path)),
                   'ledger_sha256': sha256_file(budget.path)})
    print(gate, flush=True)
    return data, reports


def previews(data, reports):
    figures = REPORT/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    views = {**VIEWS, 'opposite-isometric': (1, .85, 1)}
    sheets = {}
    for res, blocks in data.items():
        target = REPORT/f'baseline_r{res}'
        target.mkdir(exist_ok=True)
        for name, direction in views.items():
            render_view(blocks, name, target/f'{name}.png', reports[res]['palette']['rgb'], direction=direction)
        render_sections(blocks, target/'sections.png')
        sheets[res] = target
        labeled, _ = ndi.label(volume(blocks), FACE)
        sizes = np.bincount(labeled.ravel())[1:]
        principal = int(sizes.argmax())+1
        diagnostic = np.isin(labeled, np.flatnonzero(sizes == 1)+1)
        for key, mask in {'exterior_fragments': (labeled > 0) & (labeled != principal), 'isolated': diagnostic}.items():
            render_view(blocks, 'isometric', target/f'{key}.png', reports[res]['palette']['rgb'],
                        masks={key: np.argwhere(mask)})
    with Image.open(SOURCE/'reference_images/seem_reference.webp') as reference:
        reference.save(figures/'publisher_reference.png')
    for filename, names in {'geometry_views': (*views, 'sections'),
                            'surface_fragmentation': ('exterior_fragments', 'isolated')}.items():
        montage([(f'R{res} {name}', sheets[res]/f'{name}.png') for name in names for res in (64, 128)],
                figures/f'{filename}.png', 2, 520, 385)


def openings(data, reports):
    rows, views = [], []
    for res, blocks in data.items():
        parent = REPORT/'opening_grounding'
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix=f'r{res}-', dir=parent))
        palette = reports[res]['palette']['rgb']
        observer = Observer(root, blocks, palette, sha256_file(BASE/f'resolution_{res}/block_data.npz'))
        scale = SpatialScale(reports[64]['voxel_pitch']/reports[res]['voxel_pitch'])
        patches = opening_candidates(blocks, BlockGeometry(blocks), palette, virtual_interior_mask(blocks), scale, limit=None)
        audit = []
        for key, patch in patches.items():
            if patch.kind not in {'window', 'door'}:
                continue
            inventory = observer.inventory(('front', 'back', 'left', 'right'), patch.cells)
            camera = max(inventory, key=lambda name: inventory[name]['visible_target_proxy'] or 0)
            path, view, crop, camera_info = observer.observe(camera, key.lower(), patch.cells, True)
            codes = np.ravel_multi_index(np.asarray(sorted(patch.cells)).T, view.dimensions)+1
            ys, xs = np.where(np.isin(view.pixels, codes))
            record = {'resolution': res, 'candidate': key, 'semantic_hypothesis': patch.kind, 'facade': camera,
                      'observed_frame_cells': len(patch.cells), 'pairing_to_reference': 'unregistered',
                      'verified_reference_opening': False, 'geometry_verified': False, 'reason': 'no_visible_patch'}
            if len(xs):
                x0,y0,x1,y1 = map(int, (xs.min(), ys.min(), xs.max(), ys.max()))
                mask = np.zeros_like(view.pixels, dtype=bool)
                mask[y0:y1+1,x0:x1+1] = True
                result = opening_hypothesis(view, mask, {'box': [x0,y0,x1,y1]}, observer.occupied, patch.kind, spatial_scale=scale)
                record.update(geometry_verified=result.get('verified', False), reason=result['reason'])
                audit.append({**record, 'bounds_in_crop': [x0,y0,x1,y1], 'camera': camera_info,
                              'support_frame_xyz': sorted(result.get('frame', [])), 'air_xyz': sorted(result['cells']),
                              'crop_in_full_image': list(crop.bounds), 'geometry_meta': patch.geometry_metadata})
                if len([k for k,_ in views if k.startswith(f'R{res} ')]) < 4:
                    views.append((f'R{res} {key} | {result["reason"]}', path))
            rows.append(record)
        write_json(root/'candidate_geometry.json', audit)
    if rows:
        table(REPORT/'metrics/opening_metrics.csv', rows)
    if views:
        montage([('Publisher reference | camera unavailable', REPORT/'figures/publisher_reference.png'), *views],
                REPORT/'figures/opening_evidence.png', 3, 450, 320)


def benchmark(resolution):
    args = Namespace(scene='demo-building', input_dir=SOURCE, config=Path('configs/gaussian_conversion.yml'))
    _, cloud, config, _, orientation = load_input(args)
    archive = load_json(REPORT/'input_provenance.json')['archive'][str(resolution)]
    options = archive['preprocessing']['settings']
    selected, _ = point_selection(cloud, options)
    axis, units, _ = resolve_orientation(None, options, orientation)
    samples = []
    for _ in range(3):
        started = perf_counter()
        voxels = cpu_voxelize(cloud, selected, up_axis=axis, units=units, resolution=resolution,
                              offset=tuple(config['minecraft_offset']), max_voxels=config['max_voxels'])
        samples.append(perf_counter()-started)
        expected = BlockData.load_npz(BASE/f'resolution_{resolution}/block_data.npz')
        if not np.array_equal(voxels.coordinates, expected.coordinates):
            raise ValueError('CPU benchmark coordinates differ from the archived occupancy.')
    write_json(REPORT/'geometry_diagnostics'/f'benchmark_r{resolution}.json',
               {'seconds': samples, 'median_seconds': float(np.median(samples)), 'method': voxels.backend,
                'timing_scope': 'center voxelization plus opacity-weighted color aggregation, after PLY selection'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=int, choices=(64, 128))
    args = parser.parse_args()
    if args.benchmark:
        benchmark(args.benchmark)
    else:
        artifacts = audit()
        previews(*artifacts)
        openings(*artifacts)

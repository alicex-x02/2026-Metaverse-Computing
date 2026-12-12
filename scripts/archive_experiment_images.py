"""Publish existing, reviewed experiment images without touching the source files."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, unquote

from PIL import Image, ImageOps

ARCHIVE = Path('docs/results')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.svg', '.gif', '.bmp', '.tif', '.tiff', '.avif', '.ico', '.jxl',
              '.ppm', '.pgm', '.exr', '.hdr', '.heic', '.heif', '.apng', '.dds', '.tga', '.psd'}
WEB = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.avif', '.apng'}
LIMIT = 50 * 1024**2
FIELDS = ('source', 'experiment', 'scene', 'agent', 'model', 'resolution', 'category', 'status', 'reason', 'source_bytes',
          'source_sha256', 'published', 'published_bytes', 'published_sha256', 'encoding')
SCENES = ('demo-building', 'demo-train', 'detroit-observatory', 'haines-shoe-house', 'gyeongju-tower', 'spandet-kirke',
          'house-low-density', 'museum-school-house', 'exterior-capture-house', 'synthetic-house', 'funes-ani',
          'funes-pompeii', 'funes-the-hanging-sculptures-of-the-xiaoxitian', 'funes-van-castle')
REPORTS = {
    'agent-pilot': ('LLM_LIVE_EXPERIMENT', 'GPT_MODEL_COMPARISON'),
    'agent-v2': ('AGENT_V2_EXPERIMENT', 'GPT_V2_COMPARISON', 'AGENT_V2_FAILURE_ANALYSIS'),
    'agent-v3': ('AGENT_V3_EXPERIMENT', 'AGENT_V3_GENERALIZATION', 'AGENT_V3_FAILURE_ANALYSIS'),
    'agent-v4': ('AGENT_V4_EXPERIMENT', 'AGENT_V4_FAILURE_ANALYSIS'),
    'agent-v5': ('AGENT_V5_EXPERIMENT', 'AGENT_V5_FAILURE_ANALYSIS'),
    'agent-v6': ('AGENT_V6_EXPERIMENT', 'AGENT_V6_FAILURE_ANALYSIS'),
    'agent-v6-1': ('AGENT_V6_1_EXPERIMENT', 'AGENT_V6_1_FAILURE_ANALYSIS'),
    'agent-v6-2': ('AGENT_V6_2_EXPERIMENT', 'AGENT_V6_2_FAILURE_ANALYSIS'),
    'm13-generalization': ('M13_EXPERIMENT_REPORT', 'ARCHITECTURAL_3DGS_DATASET'),
    'funes-m13': ('ARCHITECTURAL_3DGS_DATASET', 'M13_EXPERIMENT_REPORT'),
    'm16-astra': ('M16_ASTRA_V5_EXPERIMENT', 'ASTRA_LUNA_FAILURE_COMPARISON'),
    'm21-resolution-study': ('M21_HIGH_RESOLUTION_EVALUATION',),
    'm22-generalization': ('M22_GENERALIZATION_EXPERIMENT', 'M22_AGENT_EVOLUTION_BENCHMARK',
                           'M22_GENERALIZATION_FAILURE_ANALYSIS'),
    'm22-1-recovery': ('M22_1_FAILED_CONDITION_RECOVERY', 'M22_AGENT_EVOLUTION_BENCHMARK'),
    'minecraft-live-deployment': ('M20_MINECRAFT_LIVE_DEPLOYMENT',),
    'minecraft_deployment': ('MINECRAFT_EXHIBITION',),
    'semantic-functional': ('LLM_AGENT_METHOD', 'LLM_AGENT_TEST_REPORT'),
    'agent_editing': ('SEMANTIC_EDITING', 'SEMANTIC_EDITING_LIVE'),
    'semantic_perception': ('SEMANTIC_EDITING_LIVE',),
    'grounding': ('SAM_GROUNDING_METHOD', 'SAM_PROMPT_AUTOMATION', 'LLM_GUIDED_SAM_LOCALIZATION'),
    'gaussian_conversion': ('GAUSSIAN_INTEGRATION', 'GAUSSIAN_DEMO_EXPERIMENT', 'GAUSSIAN_BUILDING_EXPERIMENT'),
    'mesh_conversion': ('MESH_CONVERSION',),
    'dataset_preview': ('DATASET',),
    'funes-capture-photos': ('DATASET',),
    'source-references': ('ARCHITECTURAL_3DGS_DATASET', 'GAUSSIAN_DEMO_EXPERIMENT', 'GAUSSIAN_BUILDING_EXPERIMENT'),
    'initial-baselines': ('EXPERIMENT_FRAMEWORK', 'GAUSSIAN_BUILDING_EXPERIMENT'),
    'experiments': ('EXPERIMENT_FRAMEWORK', 'AGENT_COMPARATIVE_EXPERIMENT', 'EXPERIMENT_PROTOCOL'),
}


def slug(value):
    return re.sub(r'[^a-z0-9-]+', '-', str(value).lower()).strip('-') or 'unrecorded'


def inventory(start=Path('.')):
    for root, dirs, files in os.walk(start):
        folder = Path(root)
        dirs[:] = [d for d in dirs if d not in {'.git', '_work'} and not d.startswith('.iteration_')
                   and folder/d != ARCHIVE and not (folder/d).is_symlink()]
        for name in files:
            path = folder/name
            if path.suffix.lower() in EXTENSIONS:
                yield path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exclusion(path):
    name, token = path.name.lower(), path.as_posix().lower()
    parts = path.parts
    if path.is_symlink():
        return 'Image symlink. Target content was outside the audited regular-file scope.'
    if any(part in {'.venv', '.conda', 'node_modules', '__pycache__', '.pytest_cache', '.ruff_cache', 'third_party'} for part in parts):
        return 'Vendored dependency, package sample, or cache image. Outside Reality2Craft experimental results.'
    if token.startswith('data/reconstruction/') and ('/source/' in token or name.startswith(('means_', 'sh0.', 'shn_', 'quats.', 'scales.'))):
        return 'Encoded 3DGS/SOG model attribute data. Outside the visual experiment archive.'
    material_figures = {'texture_palette.png', 'wall_sheet.png', 'roof_sheet.png', 'foundation_sheet.png',
                        'minecraft_palette_overview.png', 'roof_top_k_candidates.png', 'wall_top_k_candidates.png',
                        'material_retrieval_comparison.png', 'final_material_preview.png', 'final_texture_preview.png'}
    if ('/swatches/' in token or '/assets/minecraft/' in token or '/textures/' in token or name.endswith(('_texture.png', '-textured.png'))
            or name.removeprefix('review-') in material_figures):
        return 'Contains extracted Minecraft game textures or directly composited copies of those assets.'
    if any(x in parts for x in ('saves', 'playerdata', 'resourcepacks')) or any(x in name for x in ('desktop', 'credential', 'access-token')):
        return 'Game save, private capture, or sensitive image path requiring manual review.'
    if token.startswith(('outputs/', 'data/images/funes/')):
        return ''
    if (token.startswith('data/reconstruction/incoming/') and ('/reference_images/' in token
            or (parts[3] == 'demo-train' and name in {'00001.jpg', '00002.jpg', 'reference_image.png'}))):
        return ''
    return 'No supported experiment or redistributable reference provenance was found for this path.'


@cache
def read_metadata(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def run_metadata(path):
    for folder in path.parents:
        if len(folder.parts) < 3:
            break
        for suffix in ('run_config.json', 'input_manifest.json', 'run_manifest.json'):
            value = read_metadata(folder/suffix)
            if isinstance(value, dict) and (suffix == 'run_config.json' or value.get('identity', {}).get('resolution')):
                return value, folder.name
    return {}, ''


def category(path):
    key = path.stem.lower()
    source = path.as_posix().lower()
    if '/screenshots/' in source or 'screenshot' in key or key.startswith('minecraft_'):
        return 'minecraft'
    if path.parts[0] == 'data' or 'reference' in key or 'poster' in key:
        return 'reference'
    if any(x in key for x in ('diff', 'change_mask', 'committed_edit')):
        return 'edits'
    if any(x in source for x in ('/masks/', '/prompts/', 'grounding', 'segmentation', 'bbox', 'region_', 'localization', 'overlay')):
        return 'grounding'
    if any(x in key for x in ('opening', 'interior', 'sections', 'roof', 'tower', 'facade', 'fragment', 'floorplan')):
        return 'detail'
    if any(x in key for x in ('metric', 'runtime', 'trajectory', 'distribution', 'score', 'tradeoff', 'color_error')):
        return 'charts'
    if any(x in key for x in ('comparison', 'montage', 'before_after', 'overview', 'multiview')):
        return 'comparison'
    if any(x in key for x in ('gaussian', 'cloud', 'raw_axes', 'raw_center', 'voxel_rgb')):
        return 'geometry'
    if any(x in key for x in ('material', 'color', 'palette', 'appearance')):
        return 'materials'
    return 'views'


def identify(path):
    p = path.parts
    text = path.as_posix().lower()
    cfg, run = run_metadata(path)
    profile = cfg.get('model_profile') or {}
    model = cfg.get('actual_model_id') or cfg.get('resolved_model_id') or profile.get('model_id')
    scene = cfg.get('scene_id')
    agent = cfg.get('agent_version')
    resolution = cfg.get('resolution') or (cfg.get('identity') or {}).get('resolution')
    if p[:3] == ('data', 'images', 'funes'):
        group = 'funes-capture-photos'
    elif p[0] == 'data':
        group = 'source-references'
    elif p[1] == 'reports':
        group = p[2] if len(p) > 3 else 'report-comparisons'
    elif p[1:3] == ('experiments', '_initial'):
        group = 'initial-baselines'
        scene = next((actual for actual in SCENES if f'/{actual}/' in str(cfg.get('input_ply', ''))), scene)
    elif p[1] == 'experiments':
        group = next((group for pat, group in (('m13-', 'm13-generalization'), ('m15-', 'agent-v5'), ('m16-', 'm16-astra'))
                      if any(part.startswith(pat) for part in p)), 'experiments')
    else:
        group = p[1]
    scene = scene or next((s for s in SCENES if s in text), None)
    if not scene and group in {'agent-pilot', 'agent-v2', 'agent-v3', 'agent-v4', 'agent-v5', 'agent-v6', 'agent-v6-1',
                               'agent-v6-2', 'm16-astra', 'minecraft_deployment', 'minecraft-live-deployment',
                               'm21-resolution-study'}:
        scene = 'demo-building'
    agent_match = re.search(r'(?:agent[-_ ]?|(?<![a-z0-9]))v(6[._-]?[12]|[1-6])(?![a-z0-9])', text)
    resolution_match = re.search(r'(?:resolution[-_]|(?:^|[/_-])r)(32|64|128)(?=[/_.-]|$)', text)
    if resolution_match:
        resolution = resolution or resolution_match[1]
    if not resolution and group in {'m16-astra', 'minecraft-live-deployment', 'minecraft_deployment', 'agent-v6', 'agent-v6-1', 'agent-v6-2'}:
        resolution = 64
    if group in {'minecraft-live-deployment', 'm21-resolution-study', 'm22-generalization'} and 'screenshots' in p:
        launch = read_metadata(path.parent.parent/'deployment_manifest.json')
        shot = path.stem.replace('-facade', '')
        if group == 'm21-resolution-study' and shot in {'roof', 'spire-unresolved'}:
            shot = 'v62-r128'
        for slot in launch.get('slots', []):
            if slot['condition'] == shot:
                agent = slot.get('agent_version') or (agent if slot.get('model') else 'baseline')
                model = slot.get('model') or 'none'
                resolution = slot.get('resolution') or resolution
                break
    if not model:
        names = [value for value in ('luna', 'terra', 'sol', 'astra') if re.search(rf'(?<![a-z]){value}(?![a-z])', text)]
        model = names[0] if len(names) == 1 else 'multiple' if names else None
    models = {'luna': 'gpt-6-luna', 'terra': 'gpt-6.1-terra', 'sol': 'gpt-6.2-sol', 'astra': 'gpt-6.2-astra'}
    model = models.get(model, model)
    known_baseline = ('/baseline/' in text or p[1] == 'gaussian_conversion' or group == 'initial-baselines'
                      or path.stem.lower().startswith(('baseline-', 'baseline_')))
    if known_baseline and cfg.get('method', 'baseline') == 'baseline':
        agent, model = 'baseline', 'none'
    if not agent and agent_match:
        version = re.sub(r'[._-]', '', agent_match[1])
        agent = f'v{version[0]}-{version[1]}' if len(version) == 2 else f'v{version}'
    if group in {'m22-generalization', 'm22-1-recovery'} and (scene or agent):
        resolution = resolution or 64
        if agent and agent.startswith('v'):
            model = model or 'gpt-6-luna'
    if not agent and group == 'm16-astra':
        agent = 'v5'
    if not agent and group in {'funes-capture-photos', 'source-references', 'dataset_preview', 'mesh_conversion'}:
        agent, model = 'none', 'none'
    return {'experiment': group, 'scene': slug(scene or 'multiple-or-unrecorded'), 'agent': slug(agent or 'unrecorded'),
            'model': slug(model or 'unrecorded'), 'resolution': str(resolution or 'multiple-or-unrecorded'), 'category': category(path)}, run


def relative(source_page, target):
    return quote(os.path.relpath(target, source_page.parent).replace(os.sep, '/'), safe='/')


def prepare(row):
    path = Path(row['source'])
    row['source_bytes'] = path.stat().st_size
    if not row['reason']:
        try:
            with Image.open(path) as image:
                image.verify()
            row['source_sha256'] = file_digest(path)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            row['reason'] = f'Image could not be verified in a supported raster format ({type(error).__name__}).'
    return row


def photo(path):
    return path.as_posix().startswith(('data/images/funes/', 'outputs/dataset_preview/'))


def publish(row):
    path = Path(row['source'])
    extension = path.suffix.lower()
    original = path.read_bytes()
    if digest(original) != row['source_sha256']:
        raise ValueError(f'Source changed during audit: {path}')
    encoding = 'original bytes'
    media = original
    if photo(path):
        with Image.open(BytesIO(original)) as input_image:
            image = ImageOps.exif_transpose(input_image).convert('RGB')
            buffer = BytesIO()
            image.save(buffer, 'WEBP', quality=93, method=4)
        media, extension, encoding = buffer.getvalue(), '.webp', 'WebP quality 93 at original pixel dimensions, metadata omitted'
    elif extension not in WEB or len(media) > LIMIT:
        with Image.open(BytesIO(original)) as image:
            if getattr(image, 'n_frames', 1) != 1 or image.mode not in {'1','L','LA','P','RGB','RGBA'}:
                raise ValueError('Unsupported animation or pixel format for lossless browser conversion.')
            buffer = BytesIO()
            image.save(buffer, 'PNG', optimize=True)
        media, extension, encoding = buffer.getvalue(), '.png', 'Lossless PNG'
    if len(media) > LIMIT:
        raise ValueError('Image exceeds the 50 MiB archive target after lossless optimization.')
    sha = row['source_sha256']
    parent = ARCHIVE/'media'/slug(row['experiment'])/row['scene']/row['agent']/row['model']/row['resolution']/row['category']/sha[:12]
    stem = path.stem if len(path.stem) < 65 else path.stem[:64]
    output = parent/f'{stem}{extension}'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if file_digest(output) != digest(media):
            raise ValueError(f'Existing archive object disagrees: {output}')
    else:
        output.write_bytes(media)
    return {'published': output.as_posix(), 'published_bytes': len(media), 'published_sha256': digest(media), 'encoding': encoding}


def tabular(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, FIELDS, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**row, 'encoding': row.get('encoding') or 'not published'} for row in rows)


def report_links(group, page):
    names = REPORTS.get(group, REPORTS['experiments'])
    return ' · '.join(f'[{name.replace("_", " ").title()}]({relative(page, Path("docs")/f"{name}.md")})' for name in names)


def views(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('published'):
            groups[row['experiment']].append(row)
    master = ['# Reality2Craft experimental image archive', '',
              'The galleries include historical results, rejected proposals, failed runs, source references and native Minecraft captures.',
              'Open a gallery to inspect the embedded images in a browser. Each entry identifies its original path.',
              'A view can point to an image under another experiment when its original bytes matched exactly.',
              'The historical `demo-building` scene is Seem Kirke. `Unrecorded` labels indicate missing saved metadata.', '',
              ('[Source credits and license terms](CREDITS.md) · [Full tab-separated image index](image-index.tsv) · '
               '[Exclusions and counts](EXCLUSIONS.md)'), '', '| Experiment | Image entries | Gallery and experiment reports |',
              '| --- | ---: | --- |']
    generated = set()
    for group, entries in sorted(groups.items()):
        folder = ARCHIVE/'galleries'/slug(group)
        folder.mkdir(parents=True, exist_ok=True)
        index = folder/'README.md'
        generated.add(index)
        master.append(f'| {group} | {len(entries):,} | [Gallery]({relative(ARCHIVE/"README.md", index)}) · '
                      f'{report_links(group, ARCHIVE/"README.md")} |')
        partitions = defaultdict(list)
        for row in entries:
            partitions[tuple(row[key] for key in ('scene','agent','model','resolution','category'))].append(row)
        summaries = [f'# {group}', '', f'[Master image archive]({relative(index, ARCHIVE/"README.md")}) · {report_links(group,index)}',
                     '', '| Scene | Agent | Model | Resolution | Category | Images | Pages |', '| --- | --- | --- | --- | --- | ---: | --- |']
        for dimensions, items in sorted(partitions.items()):
            links = []
            batch = 36
            for offset in range(0, len(items), batch):
                stem = '-'.join(dimensions)
                filename = folder/f'{stem[:90]}-{digest(stem.encode())[:8]}-{offset//batch+1:02}.md'
                generated.add(filename)
                links.append(f'[{offset//batch+1}]({quote(filename.name)})')
                body = [f'# {group} · {" / ".join(dimensions)}', '', f'[Experiment image index](README.md) · {report_links(group, filename)}', '',
                        '| Image (click for full size) | Description and source |', '| --- | --- |']
                for row in items[offset:offset+batch]:
                    target = relative(filename, Path(row['published']))
                    name = Path(row['source']).stem.replace('_', ' ').replace('-', ' ')
                    source = escape(row['source']).replace('|', '&#124;')
                    description = escape(name).replace('|', '&#124;')
                    description = description.replace('[', '&#91;').replace(']', '&#93;')
                    body.append(f'| [![{description}]({target})]({target}) '
                                f'| {description}<br><code>{source}</code><br>{row["status"]} |')
                filename.write_text('\n'.join(body)+'\n', encoding='utf-8')
            summaries.append('| '+' | '.join([*dimensions, str(len(items)), ' '.join(links)])+' |')
        index.write_text('\n'.join(summaries)+'\n', encoding='utf-8')
    (ARCHIVE/'README.md').write_text('\n'.join(master)+'\n', encoding='utf-8')
    for obsolete in (ARCHIVE/'galleries').glob('*/*.md'):
        if obsolete not in generated and obsolete.read_text(encoding='utf-8').startswith('# '):
            text = obsolete.read_text(encoding='utf-8')
            if '[Experiment image index](README.md) · ' in text or '[Master image archive](../../README.md) · ' in text:
                obsolete.unlink()


def git_images(ref):
    result = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', '-z', ref]).decode('utf-8')
    return [Path(name) for name in result.split('\0') if Path(name).suffix.lower() in EXTENSIONS]


def build(previous, source_prefix=None):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(inventory(source_prefix or Path('.'))):
        reason = exclusion(path)
        metadata = {} if reason else identify(path)[0]
        rows.append({'source': path.as_posix(), 'status': 'excluded' if reason else 'candidate', 'reason': reason, **metadata})
    print(f'Inventory contains {len(rows):,} images. Hashing and validating.', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(prepare, rows))
    known = {}
    tracked = set(git_images(previous))
    current = {row['source'] for row in rows}
    history = read_index()
    historical_paths = set()
    for row in history:
        source = Path(row['source'])
        if (source_prefix and source.is_relative_to(source_prefix)
                and any(part == '_work' or part.startswith('.iteration_') for part in source.parts)):
            continue
        keep = source_prefix and row['source'] not in current
        if keep:
            rows.append(row)
        if not row['published']:
            continue
        path = Path(row['published'])
        if path.is_file() and (source_prefix or file_digest(path) == row['published_sha256']):
            historical_paths.add(path)
            known[row['source_sha256']] = {key: row[key] for key in ('published', 'published_bytes', 'published_sha256', 'encoding')}
            if not source_prefix and row['source'] not in current:
                rows.append(row)
    for path in tracked - historical_paths:
        if path.is_file():
            content = subprocess.check_output(['git', 'show', f'{previous}:{path.as_posix()}'])
            sha = digest(content)
            if file_digest(path) == sha:
                known[sha] = {'published': path.as_posix(), 'published_bytes': len(content),
                              'published_sha256': sha, 'encoding': 'already tracked'}
    by_sha = defaultdict(list)
    for row in rows:
        if source_prefix and row['source'] not in current:
            continue
        if row['reason']:
            row['status'] = 'excluded'
        elif row['source'] not in current:
            row['status'] = 'already published'
        else:
            by_sha[row['source_sha256']].append(row)

    def store(entry):
        sha, copies = entry
        canonical = min(copies, key=lambda r: (not photo(Path(r['source'])), len(r['source']), r['source']))
        try:
            mapped = known.get(sha) or publish(canonical)
        except (OSError, ValueError) as error:
            for row in copies:
                row.update(status='excluded', reason=f'Archive encoding failed ({type(error).__name__}). {error}')
            return
        for row in copies:
            row.update(mapped, status=('already published' if sha in known else 'uploaded' if row is canonical else 'exact duplicate'))

    with ThreadPoolExecutor(max_workers=6) as pool:
        for number, _ in enumerate(pool.map(store, by_sha.items()), 1):
            if number % 250 == 0:
                print(f'Stored or matched {number:,}/{len(by_sha):,} unique images.', flush=True)
    tabular(ARCHIVE/'image-index.tsv', rows)
    tabular(ARCHIVE/'excluded-images.tsv', [row for row in rows if row['reason']])
    views(rows)
    usage = Counter(row['status'] for row in rows)
    sizes = {row['published']: int(row['published_bytes']) for row in rows if row.get('published')}
    exclusions = Counter(row['reason'] for row in rows if row['status'] == 'excluded')
    stats = {'discovered': len(rows), 'published_unique': len(sizes), 'published_bytes': sum(sizes.values()),
             'largest_published_bytes': max(sizes.values()), 'statuses': dict(usage), 'excluded_by_reason': dict(exclusions)}
    (ARCHIVE/'audit.json').write_text(json.dumps(stats, indent=2)+'\n', encoding='utf-8')
    summary = ['# Archive audit and exclusions', '', '[Master index](README.md) · [Every excluded original path and reason](excluded-images.tsv)',
               '', (f'Discovered **{len(rows):,}** original images. The public archive references **{len(sizes):,}** unique images '
                    f'and **{sum(sizes.values())/1024**2:,.1f} MiB** of image bytes.'), '', '| Disposition | Original paths |', '| --- | ---: |',
               *[f'| {reason} | {count:,} |' for reason,count in usage.items()], '', '| Exclusion reason | Images |', '| --- | ---: |',
               *[f'| {reason} | {count:,} |' for reason,count in exclusions.items()]]
    (ARCHIVE/'EXCLUSIONS.md').write_text('\n'.join(summary)+'\n', encoding='utf-8')
    print(json.dumps(stats, indent=2), flush=True)


def read_index():
    if not (ARCHIVE/'image-index.tsv').is_file():
        return []
    with (ARCHIVE/'image-index.tsv').open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file, delimiter='\t'))


def refresh_views():
    rows = read_index()
    for row in rows:
        if row['published'] and Path(row['source']).is_file():
            row.update(identify(Path(row['source']))[0])
    tabular(ARCHIVE/'image-index.tsv', rows)
    tabular(ARCHIVE/'excluded-images.tsv', [row for row in rows if row['reason']])
    views(rows)


def verify(source_prefix=None):
    rows = read_index()
    selected = [r for r in rows if not source_prefix or Path(r['source']).is_relative_to(source_prefix)]
    items = {r['published']: r for r in selected if r['published']}
    for name, row in items.items():
        path = Path(name)
        if path.stat().st_size != int(row['published_bytes']) or file_digest(path) != row['published_sha256']:
            raise ValueError(f'Archive digest mismatch: {path}')
    counts = Counter()
    if source_prefix:
        groups = {row['experiment'] for row in selected if row['published']}
        galleries = (ARCHIVE/'galleries'/group for group in groups)
        pages = [ARCHIVE/'README.md', ARCHIVE/'EXCLUSIONS.md', *(page for group in galleries for page in group.rglob('*.md'))]
        counted = [row for row in rows if row['experiment'] in groups]
    else:
        pages = sorted(ARCHIVE.rglob('*.md'))
        counted = rows
    for page in pages:
        content = page.read_text(encoding='utf-8')
        links = re.findall(r'(?:\]\(([^\s)]+)\)|(?:href|src)="([^"]+)")', content)
        for markdown, html in links:
            link = markdown or html
            if link.startswith(('https://', 'http://', '#')):
                continue
            # Check both embeds and their clickable full-image targets.
            target = page.parent/unquote(link.partition('#')[0])
            if not target.exists():
                raise ValueError(f'Broken relative link {link} in {page}')
            counts['relative_links'] += 1
        counts['embeds'] += content.count('![')
    if counts['embeds'] != sum(bool(row['published']) for row in counted):
        raise ValueError('The embedded gallery count differs from the published source-row count.')
    print(json.dumps({'verified_image_hashes': len(items), **counts}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('build', 'index', 'verify'))
    cli.add_argument('--previous', default='origin/main')
    cli.add_argument('--source-prefix', type=Path, help='Publish one source subtree while preserving all prior entries.')
    args = cli.parse_args()
    if args.action == 'build':
        build(args.previous, args.source_prefix)
    elif args.action == 'index':
        refresh_views()
    else:
        verify(args.source_prefix)

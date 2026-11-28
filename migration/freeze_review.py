"""Freeze and verify local A1 review evidence without downloading assets.

This is a replay checkpoint, not a claim that the solver generalizes to new
episodes. Missing remote dependencies and inaccessible galleries stay explicit.
Uses only the Python standard library; never starts a simulator or changes input.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(args):
    source, output, evidence = args.artifacts.resolve(), args.snapshot.resolve(), args.evidence.resolve()
    repo = Path(__file__).resolve().parents[1]
    require(not output.exists(), "Snapshot already exists; choose a new name")
    require(not evidence.exists(), "Evidence directory already exists; choose a new name")
    rows = read(source / "index.json")
    require(len(rows) == len({r['key'] for r in rows}), "Duplicate task keys")
    records, copied = [], {}

    def preserve(path, relative):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        actual = digest(dest)
        require(actual == digest(path), f"Input changed during capture: {path}")
        copied[str(relative)] = {"sha256": actual, "bytes": dest.stat().st_size}
        return actual

    for row in rows:
        key = row['key']
        require(Path(key).name == key and key not in ('.', '..'), "Unsafe task key")
        task = source / key
        motion = digest(task / "worker.npz")
        analysis = read(task / "analysis.json")
        require(motion == analysis['worker_sha256'], f"Stale analysis: {key}")
        preserve(task / "worker.npz", Path(key) / "worker.npz")
        # Preserve recipe/evaluation metadata separately from source data and assets.
        for path in sorted(task.rglob("*.json")):
            preserve(path, Path(key) / "metadata" / path.relative_to(task))
        views, sources, external = {}, [], []
        for view in (row['recorded_view'], 'front'):
            require(Path(view).name == view and view not in ('.', '..'), "Unsafe view")
            render = source / "review" / key / view
            info, receipt = read(render / "input.json"), read(render / "render.json")
            camera = task / view / "extrinsics.npz"
            inputs = receipt['inputs']
            require(inputs[0] == motion == info['worker_sha256'], f"Stale motion: {key}/{view}")
            require(inputs[1] == digest(camera), f"Stale camera: {key}/{view}")
            require(receipt['frames'] == row['frames'], f"Frame count: {key}/{view}")
            pair = render / "pair.mp4"
            require(digest(pair) == receipt['output_sha256'], f"Video hash: {key}/{view}")
            for path in (camera, render / "input.json", render / "render.json"):
                preserve(path, Path(key) / view / path.name)
            sources.append(receipt['output_sha256'])
            views[view] = {'input': info, 'render': receipt, 'video_path': str(pair)}
            for name, value in info.items():
                if isinstance(value, str) and value.startswith('/') and name != 'worker':
                    expected = inputs[2] if name == 'stage' else inputs[3] if name == 'robot' else None
                    external.append({'role': name, 'path': value, 'expected_sha256': expected,
                                     'status': 'requires_runtime_check'})
        video = source / "review/videos" / (key + '.mp4')
        rec = read(video.with_suffix('.json'))
        require(digest(video) == rec['sha256'], f"Triplet hash: {key}")
        require(rec['sources'][1:] == sources, f"Mixed triplet sources: {key}")
        require(rec['frames'] == row['frames'], f"Triplet frames: {key}")
        preserve(video.with_suffix('.json'), Path(key) / 'triplet.json')
        liquid = read(task / 'liquid.json') if (task / 'liquid.json').exists() else None
        if liquid:
            external.append({'role': 'liquid_surface', 'path': str(Path(
                '/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-anatomy') / key /
                liquid.get('cache_directory', 'liquid') / 'surface.npz'),
                'expected_sha256': liquid['geometry_sha256'], 'status': 'requires_runtime_check'})
        record = dict(task=row, motion_sha256=motion, views=views, video=rec,
                      video_path=str(video), analysis=analysis, external_inputs=external,
                      scope='Local render receipts match motion/cameras/videos; remote assets not checked')
        write(evidence / 'tasks' / (key + '.json'), record)
        records.append(record)

    for name, path in {
        'camera_renderer.py': source / 'camera_renderer.py',
        'worker_skin.py': repo / 'work/a1-idle-review/worker_skin.py',
        'replay.py': repo / 'work/a1-all-anatomy/replay.py',
        'fluid_renderer.py': repo / 'work/a1-all-anatomy/fluid_renderer.py',
        'fluid_render_support.py': repo / 'work/a1-all-anatomy/fluid_render_support.py',
    }.items():
        preserve(path, Path('code') / name)
    preserve(source / 'index.json', Path('index.json'))
    approval = source / 'affordance-review/human-approval.json'
    if approval.exists():
        preserve(approval, Path('human-approval.json'))
    page = {'path': str(args.page), 'status': 'not_checked'}
    try:
        page.update(sha256=digest(args.page), bytes=args.page.stat().st_size,
                    status='file_hash_only_not_embedded_bundle_audit')
    except OSError as exc:
        page.update(status='unavailable', error=type(exc).__name__)
    manifest = dict(
        schema=1, source_commit=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(),
        artifact_root=str(source), snapshot_root=str(output), tasks=len(rows),
        frames=sum(r['frames'] for r in rows), files=copied, page=page,
        status='local_evidence_verified_remote_replay_pending',
        caveats=[
            'A solved-motion checkpoint; not proof of cross-episode solver generalization.',
            'No fresh GPU rerender was performed by this command.',
            'Renderer source at freeze time is saved; old receipts do not pin its source hash.',
            'Runtime USD dependencies, textures, dynamic caches and environment must be audited on server.',
            'Videos remain at their recorded paths; no large media or assets were duplicated.',
        ],
    )
    write(output / 'manifest.json', manifest)
    write(evidence / 'manifest.json', manifest)
    print(json.dumps({'tasks': len(rows), 'snapshot_files': len(copied), 'bytes': sum(r['bytes'] for r in copied.values()),
                      'status': manifest['status'], 'page': page['status']}))


def verify(args):
    manifest = read(args.snapshot / 'manifest.json')
    failures = []
    for relative, rec in manifest['files'].items():
        path = args.snapshot / relative
        if not path.is_file() or digest(path) != rec['sha256']:
            failures.append(relative)
    require(not failures, 'Snapshot mismatches: ' + ', '.join(failures))
    print(f"SNAPSHOT_OK: {len(manifest['files'])} files; does not certify external runtime assets")


def runtime(args):
    record = read(args.record)
    mappings = []
    for entry in args.map_root:
        old, sep, new = entry.partition('=')
        require(bool(sep) and Path(old).is_absolute() and Path(new).is_absolute(), 'Use OLD=NEW absolute roots')
        mappings.append((Path(old), Path(new)))
    mappings.sort(key=lambda x: len(x[0].parts), reverse=True)
    results = []
    for item in record['external_inputs']:
        path = Path(item['path'])
        for old, new in mappings:
            try:
                path = new / path.relative_to(old)
                break
            except ValueError:
                continue
        result = dict(item, resolved_path=str(path), status='missing')
        if path.exists():
            expected = item['expected_sha256']
            if expected and path.is_file():
                result['actual_sha256'] = digest(path)
                result['status'] = 'match' if expected == result['actual_sha256'] else 'mismatch'
            else:
                result['status'] = 'exists_unpinned'
        results.append(result)
    write(args.output, {'task': record['task']['key'], 'inputs': results,
                        'scope': 'Direct input check only; recursively audit USD assets and environment separately'})
    require(all(r['status'] in ('match', 'exists_unpinned') for r in results), 'Runtime inputs missing or changed; see report')
    print('DIRECT_INPUTS_PRESENT; unpinned/recursive asset dependencies still require verification')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('freeze')
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--page', type=Path, required=True)
    p.set_defaults(func=freeze)
    p = commands.add_parser('verify')
    p.add_argument('--snapshot', type=Path, required=True)
    p.set_defaults(func=verify)
    p = commands.add_parser('check-runtime')
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--map-root', action='append', default=[])
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=runtime)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()

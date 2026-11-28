"""Replay the archived Worker, camera and episode. Asset mounts can be relocated with --map-root OLD=NEW."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ORIGINAL_RUN = Path('/mnt/data/pengjiaqi/egoengine-workspace/run')

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()

def check(path, digest):
    if not path.is_file() or sha(path) != digest:
        raise ValueError(f'Missing or changed replay input: {path}')

def resolve(path, mounts):
    path = Path(path)
    for old, new in mounts:
        try:
            return new / path.relative_to(old)
        except ValueError:
            continue
    return path

def stage_input(here, original, expected, out, mounts):
    # Prefer the actual published layer bundled with this task, then its installed copy.
    archived = here / 'replay.usda'
    source = archived if archived.is_file() and sha(archived) == expected else resolve(original, mounts)
    check(source, expected)
    if source.suffix != '.usda':
        return source
    dependencies = {}
    def reference(match):
        name = match.group(1)
        if not name.startswith('/'):
            return match.group(0)
        path = resolve(name, mounts)
        if not path.is_file():
            raise FileNotFoundError(f'Missing USD dependency {path}. Supply the corresponding --map-root.')
        dependencies[name] = str(path)
        return '@' + str(path) + '@'
    original_text = source.read_text()
    text = re.sub(r'@([^@\n]+)@', reference, original_text)
    if source == archived and (here / 'scene-check.json').is_file():
        receipt = json.loads((here / 'scene-check.json').read_text())
        if receipt.get('source_stage_sha256'):
            check(resolve(receipt['source_stage'], mounts), receipt['source_stage_sha256'])
    if text == original_text:
        return source
    layout = out / 'registered_scene'
    layout.mkdir(parents=True, exist_ok=True)
    dest = layout / 'replay.usda'
    dest.write_text(text)
    (layout / 'relocation.json').write_text(json.dumps(dict(published_sha256=expected, resolved_sha256=sha(dest), references=dependencies), indent=2))
    return dest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--map-root', action='append', default=[], metavar='OLD=NEW')
    parser.add_argument('--check-only', action='store_true', help='Prepare and verify all replay inputs without launching Isaac.')
    parser.add_argument('--eyes', action='store_true', help='Use the supplementary native Worker eye pass alongside the front camera')
    args = parser.parse_args()
    mounts = [(ORIGINAL_RUN, args.run.resolve())]
    for entry in args.map_root:
        old, sep, new = entry.partition('=')
        if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():
            parser.error('--map-root requires two absolute directories')
        mounts.append((Path(old), Path(new)))
    mounts.sort(key=lambda pair: -len(pair[0].parts))
    here = Path(__file__).resolve().parent
    motion = here / 'worker.npz'
    cfg = json.loads((here / 'config.json').read_text())
    check(motion, cfg['worker_sha256'])
    if 'worker_skin_sha256' in cfg:
        check(args.run / 'a1-camera-release/worker_skin.py', cfg['worker_skin_sha256'])
    views = []
    for cam in sorted(here.glob('*/extrinsics.npz')):
        view = cam.parent
        if view.name != 'front' and ((view.name == 'optional-eyes') != args.eyes):
            continue
        record = json.loads((view / 'render.json').read_text())
        info = json.loads((view / 'input.json').read_text())
        data = args.output.resolve() / view.name
        data.mkdir(parents=True, exist_ok=True)
        worker, camera, stage, robot = record['inputs']
        check(motion, worker)
        check(cam, camera)
        for key, value in list(info.items()):
            if isinstance(value, str) and value.startswith('/'):
                info[key] = str(resolve(value, mounts))
        info['stage'] = str(stage_input(here, info['stage'], stage, args.output.resolve(), mounts))
        if (here / 'scene-check.json').is_file():
            info['original'] = str(here)
        check(Path(info['robot']), robot)
        info.update(worker=str(motion), worker_sha256=worker)
        (data / cam.name).write_bytes(cam.read_bytes())
        (data / 'input.json').write_text(json.dumps(info))
        views.append(data)
    if len(views) != 2:
        raise ValueError(f'Expected the head and front cameras, found {len(views)}')
    if args.check_only:
        print('Verified both cameras, the archived Worker, the stage and the original robot recording.')
        return
    runner = [args.run / 'a1-camera-release/render.py']
    pinned = here / 'camera_renderer.py'
    env = os.environ.copy()
    if 'scene_renderer_sha256' in cfg:
        check(pinned, cfg['scene_renderer_sha256'])
        env['A1_CAMERA_RENDER_ROOT'] = str(runner[0].parent)
        runner = [pinned]
    if (here/'liquid.json').exists():
        surface=args.run/'a1-all-anatomy'/cfg['key']/json.loads((here/'liquid.json').read_text()).get('cache_directory','liquid')
        check(surface/'surface.npz',json.loads((here/'liquid.json').read_text())['geometry_sha256'])
        env['A1_BAKED_SURFACE']=str(surface)
        env['A1_PINNED_RENDERER']=str(pinned)
        runner=[here/'methods'/'fluid_renderer.py']
    if cfg.get('jacket_fit'):
        runner.insert(0, here / 'render_jacket.py')
    subprocess.run(['bash', args.run / 'run_env41.sh', *runner, *views], check=True, env=env)

if __name__ == '__main__':
    main()

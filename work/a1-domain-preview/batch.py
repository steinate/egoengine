"""Render complete A1 Human Ego episodes concurrently. Run inside the deployed Isaac 4.1 environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from variants import HOLD_WINDOWS, create

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent
FFMPEG = RUN.parent / 'egoengine/work/robodojo-human/media-bin/ffmpeg'
LIBRARY = Path('/sim-oss/myData-A1/sim/official_sim_assets')
ENCODING = ('-vf', 'crop=iw/2:ih:iw/2:0', '-an', '-c:v', 'libx264',
            '-threads', '2', '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart')


def sha(path):
    with Path(path).open('rb') as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def fingerprint(meta, stage):
    # Include external replay inputs that the scene loader or surface renderer reads.
    layout = Path(meta['layout'])
    inputs = [meta['stage'], meta['worker'], meta['robot'], layout/'fit.json',
              layout/'motion.npz',
              ROOT/'sample_skin.py', stage/'pose.npz', stage/'extrinsics.npz']
    if read(layout/'fit.json')['kind'] == 'rigid':
        inputs.append(RUN/'a1-basic-review'/layout.name/'looks.json')
    surface = meta['renderpeople']
    for name, expected in surface['files'].items():
        if sha(ROOT/'assets'/surface['name']/name) != expected:
            raise ValueError(f'Character asset changed: {name}')
    payload = [meta, [sha(item) for item in inputs], ENCODING]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def reusable(current, expected):
    try:
        mark = read(current/'complete.json')
        return (mark['input_sha256'] == expected and
                all(sha(current/file) == mark['files'][file]
                    for file in ('pair.mp4', 'human_ego.mp4', 'render.json',
                                 'input.json', 'extrinsics.npz', 'pose.npz')))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def verify_ego(stage, meta):
    query = 'stream=width,height:frame=best_effort_timestamp_time'
    result = subprocess.check_output([FFMPEG.with_name('ffprobe'), '-v', 'error',
               '-select_streams', 'v:0', '-show_entries', query, '-of', 'json', stage/'human_ego.mp4'])
    probe = json.loads(result)
    video = probe['streams'][0]
    if (video['width'], video['height']) != (640, 360):
        raise ValueError('Unexpected ego resolution')
    pts = np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])
    with np.load(stage/'extrinsics.npz') as calibration:
        times = calibration['timestamp_s']
    if len(pts) != meta['frames'] or pts.shape != times.shape:
        raise ValueError('Encoded episode is incomplete')
    np.testing.assert_allclose(pts, times - times[0], rtol=0, atol=.001)


def run_job(args, task, seed, gpu, run_id):
    job = args.output/f'seed-{seed}'/task
    job.mkdir(parents=True, exist_ok=True)
    current = job/'current'
    log = job/f'{run_id}.log'
    with (job/'.lock').open('a') as lock, log.open('a') as stream:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=job, prefix='.prepare-') as temp:
            stage = Path(temp)/'result'
            meta = create(ROOT, args.library, seed, task, destination=stage,
                          hold_window=args.profiles[task])
            expected = fingerprint(meta, stage)
            if reusable(current, expected):
                return 'skipped'
            env = {**os.environ, 'A1_RENDER_GPU': str(gpu)}
            # Keep the lock held by the child too if the scheduler is interrupted.
            child = dict(stdout=stream, stderr=subprocess.STDOUT, env=env,
                         pass_fds=(lock.fileno(),), check=True)
            subprocess.run([sys.executable, ROOT/'render.py', stage], **child)
            if (stage/'error.log').exists():
                raise RuntimeError((stage/'error.log').read_text().strip().splitlines()[-1])
            receipt = read(stage/'render.json')
            if (receipt['domain'] != meta['domain'] or receipt['frames'] != meta['frames']
                    or receipt['output_sha256'] != sha(stage/'pair.mp4')
                    or receipt['max_pts_error_s'] >= .001 or receipt['max_camera_matrix_error'] >= 1e-7):
                raise ValueError('Renderer receipt did not match the requested episode')
            subprocess.run([FFMPEG, '-v', 'error', '-nostdin', '-i', stage/'pair.mp4',
                            *ENCODING, stage/'human_ego.mp4'], **child)
            verify_ego(stage, meta)
            files = {name: sha(stage/name) for name in
                     ('human_ego.mp4','pair.mp4','render.json','input.json','extrinsics.npz','pose.npz')}
            write(stage/'complete.json', dict(input_sha256=expected, files=files, gpu=gpu,
                                             frames=meta['frames'], seed=seed, task=task))
            result = job/f'result-{run_id}'
            stage.rename(result)
            link = Path(temp)/'current'
            link.symlink_to(result.name)
            link.replace(current)
    return 'rendered'


def parse_seeds(values):
    seeds = []
    for value in values:
        if ':' not in value:
            seeds.append(int(value))
            continue
        start, end = map(int, value.split(':'))
        if start >= end:
            raise ValueError('Seed range must be increasing, e.g. 0:10')
        seeds.extend(range(start, end))
    return list(dict.fromkeys(seeds))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tasks', nargs='+', help='Default: all registered tasks')
    cli.add_argument('--task-config', type=Path, help='JSON with additional {task: [side, start, stop]} hold windows')
    cli.add_argument('--seeds', nargs='+', required=True, help='Integers or half-open ranges, e.g. 16 19 or 0:10')
    cli.add_argument('--gpus', nargs='+', type=int, default=[0], help='Isaac/Kit device indices')
    cli.add_argument('--workers-per-gpu', type=int, default=1)
    cli.add_argument('--retries', type=int, default=0, help='Extra attempts per failed job')
    cli.add_argument('--output', type=Path, default=ROOT/'batches')
    cli.add_argument('--library', type=Path, default=LIBRARY)
    args = cli.parse_args()
    if args.workers_per_gpu < 1 or args.retries < 0 or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        cli.error('Use distinct nonnegative GPUs, positive workers, and nonnegative retries')
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        cli.error(str(exc))
    args.profiles = dict(HOLD_WINDOWS)
    if args.task_config:
        try:
            for task, window in read(args.task_config).items():
                if not task or not task.isidentifier() or len(window) != 3:
                    raise ValueError(f'invalid task or hold window: {task}')
                side, start, stop = window
                if side not in ('l', 'r') or type(start) != int or type(stop) != int or not 0 <= start < stop:
                    raise ValueError(f'invalid hold window for {task}')
                args.profiles[task] = tuple(window)
        except (ValueError, AttributeError, TypeError, OSError) as exc:
            cli.error(str(exc))
    tasks = list(dict.fromkeys(args.tasks or args.profiles))
    unknown = set(tasks) - args.profiles.keys()
    if unknown:
        cli.error(f'Unregistered tasks: {sorted(unknown)}. Available: {list(args.profiles)}')
    args.output = args.output.resolve()
    args.library = args.library.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = Queue()
    for seed in seeds:
        for task in tasks:
            jobs.put((task, seed))
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:10]

    def consume(gpu):
        results = []
        while True:
            try:
                task, seed = jobs.get_nowait()
            except Empty:
                return results
            start = datetime.now(timezone.utc).isoformat()
            print(f'START gpu={gpu} seed={seed} {task}', flush=True)
            record = dict(task=task, seed=seed, gpu=gpu, started_at=start)
            for attempt in range(1, args.retries+2):
                try:
                    record['status'] = run_job(args, task, seed, gpu, run_id)
                    break
                except Exception as exc:
                    print(f'ERROR gpu={gpu} seed={seed} {task}: {exc}', file=sys.stderr, flush=True)
                    record.setdefault('errors', []).append(str(exc))
                    record['status'] = 'failed'
            record.update(attempts=attempt, finished_at=datetime.now(timezone.utc).isoformat())
            task_dir = args.output/f'seed-{seed}'/task
            record['log'] = str(task_dir/f'{run_id}.log')
            if record['status'] != 'failed':
                record['video'] = str((task_dir/'current').resolve()/'human_ego.mp4')
            print(f"{record['status'].upper()} seed={seed} {task}", flush=True)
            results.append(record)

    devices = (args.gpus * args.workers_per_gpu)[:jobs.qsize()]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(consume, gpu) for gpu in devices]
        results = [row for future in futures for row in future.result()]
    report = args.output/f'batch-{run_id}.json'
    write(report, sorted(results, key=lambda row: (row['seed'], row['task'])))
    print(f'Report: {report}', flush=True)
    return int(any(row['status']=='failed' for row in results))


if __name__ == '__main__':
    sys.exit(main())

"""Run additional full-body and temporal passes after the first three fits have been measured."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time

run = Path.cwd()
root = run / 'a1-body-contact'
wanted = [
    report.stem for report in (root / 'before').glob('*.json')
    if max(p['peak_mm'] for p in json.loads(report.read_bytes()).values()) > 22
]

def run_pass(task, attempt, script, *arguments):
    log = root / f'final-{attempt}-{task}.log'
    with log.open('w') as output:
        return subprocess.run(
            ['bash', run / 'a1-hoi-refinement/runtime.sh', root / script, task, *map(str, arguments)],
            stdout=output, stderr=subprocess.STDOUT,
        ).returncode

with ThreadPoolExecutor(max_workers=2) as pool:
    running = {}
    attempted = set()
    while True:
        running = {k: f for k, f in running.items() if not f.done()}
        pending = [k for k in wanted if not (root / 'final' / k / 'check.json').exists()]
        if not pending:
            break
        for key in pending:
            if len(running) >= 2:
                break
            if key in running:
                continue
            for last, attempt, script in [(2,3,'plan.py'), (3,12,'retime_joints.py')]:
                base = root / 'candidates' / str(last) / key / 'check.json'
                check = root / 'candidates' / str(attempt) / key / 'check.json'
                if check.exists() or not base.exists() or (key, attempt) in attempted:
                    continue
                if json.loads(base.read_bytes())['ok']:
                    break
                if key == 'open_the_microwave_right_arm_part1':
                    continue
                args = [attempt] if script == 'plan.py' else [last, attempt]
                running[key] = pool.submit(run_pass, key, attempt, script, *args)
                attempted.add((key, attempt))
                break
        time.sleep(10)

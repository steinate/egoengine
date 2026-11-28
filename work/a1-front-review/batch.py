"""Restartable per-GPU lanes, with a fresh Isaac process for every four stages."""
from pathlib import Path
import json,subprocess,sys,time
root=Path(__file__).resolve().parent
run=root.parent
lane,lanes=map(int,sys.argv[1:3])
jobs=sorted((root/'front').glob('*/input.json'))
assert len(jobs)==90
# Distribute CPU/GPU time by number of frames; put a representative small task first in each lane.
bins=[[] for _ in range(lanes)]
length=[0]*lanes
for p in sorted(jobs,key=lambda p:-json.loads(p.read_text())['frames']):
    i=length.index(min(length));bins[i].append(p.parent);length[i]+=json.loads(p.read_text())['frames']
jobs=sorted(bins[lane],key=lambda p:json.loads((p/'input.json').read_text())['frames'])
for attempt in range(2):
    remaining=[d for d in jobs if not (d/'render.json').is_file()]
    for i in range(0,len(remaining),4):
        group=remaining[i:i+4]
        with (root/f'lane-{lane}-{attempt}-{i}.log').open('w') as log:
            subprocess.run(['bash',run/'run_env41.sh',root/'render.py',*group],cwd=run,stdout=log,stderr=subprocess.STDOUT)
    if all((d/'render.json').is_file() for d in jobs):break
raise SystemExit(int(any(not (d/'render.json').is_file() for d in jobs)))

"""Render on the exact camera and appearance of the seed being reviewed."""
from pathlib import Path
import json, hashlib, shutil, sys
root=Path(__file__).resolve().parent
run=root.parent
task='insert_the_markpen_in_penholder_right_arm'
seed=int(sys.argv[1])
original=run/f'a1-domain-batch/batches/seed-{seed}'/task/'current'
config=json.loads((original/'input.json').read_text())
person=config['renderpeople']['name']
revised=root/'candidates'/person
recipe=json.loads((revised/'grasp.json').read_text())
assert recipe['source_pose_sha256']==config['renderpeople']['pose_sha256']
dst=root/f'preview-{seed}'
dst.mkdir(exist_ok=True)
for filename in ('pose.npz','grasp.json'):shutil.copyfile(revised/filename,dst/filename)
shutil.copyfile(original/'extrinsics.npz',dst/'extrinsics.npz')
assert hashlib.sha256((dst/'pose.npz').read_bytes()).hexdigest()==recipe['pose_sha256']
config['renderpeople']['pose_sha256']=recipe['pose_sha256']
(dst/'input.json').write_text(json.dumps(config,indent=2))

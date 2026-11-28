from pathlib import Path
import json,subprocess,os,sys
root=Path(__file__).resolve().parent
rows=json.loads((root/'baseline.json').read_text())['tasks']
pilots={'pick_the_package_on_conveyor','sort_the_rubbish_1l2r','heat_the_food_in_the_microwave'}
targets={'穿目标物','穿桌面','穿机构外壳','布面相交','物体先动','手肘内拐','身体自碰','握持支撑'}
keys=[r['key'] for r in rows if any(i['tag'] in targets for i in r['issues'])]
(root/'target-keys.json').write_text(json.dumps(keys))
keys=[k for k in keys if k not in pilots];jobs=[]
for lane in range(3):
    with (root/f'solve{lane}.log').open('w') as log:
        jobs.append(subprocess.Popen(['bash',root/'offline.sh',root/'solve.py',*keys[lane::3]],stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')))
for job in jobs:job.wait()

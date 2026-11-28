"""Render geometrically eligible clips and log any native render failures."""
from pathlib import Path
import subprocess,json,time
root=Path(__file__).resolve().parent;run=root.parent;keys=json.loads((root/'keys.json').read_text())
rows={r['key']:r for r in json.loads((run/'a1-grasp-audit-1126/batch.json').read_text())};done=set()
while True:
    scores=list(root.glob('scores/*.json'));new=[]
    for file in scores:
        k=file.stem;s=json.loads(file.read_text())
        if s['rejections'] or any(s['after'][x] for x in ['穿目标表面','穿桌面','穿机身','物体先动','运动中脱离']):continue
        v=rows[k]['recorded_view']
        if k in done or v=='aligned' or all((root/'smooth'/k/t/'render.json').exists() for t in (v,'front')):continue
        new.append(k)
    if new:
        new.sort(key=lambda k:(k!='heat_the_food_in_the_microwave',k))
        for k in new:
            with (root/(k+'.native.log')).open('w') as log:
                subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',*[root/'smooth'/k/t for t in (rows[k]['recorded_view'],'front')]],stdout=log,stderr=log)
            done.add(k)
    elif (root/'fits-finished').exists() or len(scores)==len(keys):break
    else:time.sleep(2)

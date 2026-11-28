"""Render one eligible solution per task first and avoid duplicate native processes."""
import json,os,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent;run=root.parent
rows={r['key']:r for r in json.loads((run/'a1-grasp-audit-1126/batch.json').read_text())}
def work(item):
 k,d=item;v=rows[k]['recorded_view'];ds=[d/'smooth'/k/name for name in [v,'front']]
 with (d/(k+'.central-render.log')).open('w') as f:
    subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',*ds],stdout=f,stderr=f)
 print(k,d.name,[p.name for p in ds if (p/'render.json').is_file()],flush=True)
def batch():
 options={};have=set();live=set()
 for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=[os.fsdecode(q) for q in p.read_bytes().split(b'\0')]
    except OSError:continue
    if any(a.endswith('/a1-camera-release/render.py') for a in args[1:3]):
        live.update(Path(a).parent.name for a in args[2:] if '/smooth/' in a)
 for d in run.glob('a1-contact-refit-v*'):
    if int(d.name.split('-v')[-1])<11:continue
    for f in d.glob('scores/*.json'):
        s=json.loads(f.read_text());k=f.stem;z=s['after']
        if rows[k]['recorded_view']=='aligned' or s['rejections'] or any(z[j] for j in ['穿目标表面','穿桌面','穿机身','物体先动','运动中脱离']):continue
        if len(list((d/'smooth'/k).glob('*/render.json')))==2:have.add(k);continue
        level=(z['指垫出画'],z['前臂遮挡风险'],z['肘内偏'],s['smoothness'][1]['arm_jerk'][1])
        if k not in options or level<options[k][0]:options[k]=(level,d)
 jobs=[(k,d) for k,(v,d) in options.items() if k not in have|live];print('scheduled',[(k,d.name) for k,d in jobs],flush=True)
 with ThreadPoolExecutor(3) as ex:list(ex.map(work,jobs))
if __name__=='__main__':batch()

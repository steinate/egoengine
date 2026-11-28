"""Sequentially relinearize the food, oven and native fingers at the realized FK pose."""
import json,subprocess,sys,shutil,time
from pathlib import Path
initial=Path(__file__).resolve().parent;run=initial.parent;key='heat_the_food_in_the_microwave'
solver=(initial/'fit_surface.py').read_text()
solver=solver.replace('fr[::3]','fr[::2]').replace('],1.2,axis=0)','],1.1,axis=0)').replace('add(n,d,.35,2.)','add(n,d,1.05,4.5)').replace('if d[i]>1.6:','if d[i]>2.4:').replace('(1.6-d[i])*1.2','(2.4-d[i])*1.2').replace('for _ in range(10):','for _ in range(14):')
def begin(v,parent):
    dest=run/('a1-contact-refit-v'+str(v));dest.mkdir(exist_ok=True)
    for f in ('metrics.py','grade.py','auditgeom.py','arms.py','polish.py','offline.sh','evaluate.py'):
        shutil.copyfile(initial/f,dest/f)
    (dest/'fit_surface.py').write_text(solver)
    (dest/'keys.json').write_text(json.dumps({key:parent.name}))
    for cmd in ('fit_surface.py','evaluate.py'):
        with (dest/(cmd+'.log')).open('w') as out:subprocess.run(['bash',dest/'offline.sh',dest/cmd,key],cwd=dest,stdout=out,stderr=out,check=True)
    return dest
if __name__=='__main__':
    cur=initial
    for v in (17,18,19,20):
        cur=begin(v,cur);s=json.loads((cur/'scores'/(key+'.json')).read_text());print(v,s['after'],s['rejections'],flush=True)
        if not s['after']['穿目标表面'] and not s['after']['穿机身']:break

"""Refine remaining contact segments, starting with the least risky measured parent per task."""
from pathlib import Path
import sys,json,subprocess,shutil
from concurrent.futures import ThreadPoolExecutor
run=Path(__file__).resolve().parent.parent
load=lambda p:json.loads(p.read_text())
jobs=load(run/'a1-contact-refit-v11/keys.json')
def choose(k,last):
    source=jobs[k];d0=run/('a1-grasp-audit-1126' if source=='baseline' else source)
    base=load(run/'a1-contact-refit/scores'/(k+'.json'))['before'] if source=='baseline' else load(d0/'scores'/(k+'.json'))['after']
    opts=[]
    for version in [source,*['a1-contact-refit-v'+str(i) for i in [11,12,13,15,*range(21,last)]]]:
        if version=='baseline':z=base;rej=[]
        else:
            sf=run/version/'scores'/(k+'.json')
            if not sf.exists():continue
            st=load(sf);z=st['after'];rej=st['rejections'] if version!=source else []
        cost=z['穿目标表面']+.9*z['穿机身']+1.8*z['穿桌面']+3*z['物体先动']+2*z['运动中脱离']+.5*z['双指支撑不足']+2*z['躯干包络']+15*len(rej)
        opts.append((cost,version))
    return min(opts)[1]
def stage(n,method):
    d=run/('a1-contact-refit-v'+str(n));d.mkdir(exist_ok=True);old=run/'a1-contact-refit-v11'
    for f in ('offline.sh','metrics.py','grade.py','auditgeom.py','polish.py','arms.py','evaluate.py','track.py'):
        fr=old/f
        if not fr.exists():fr=run/'a1-contact-refit-v12'/f
        shutil.copyfile(fr,d/f)
    src=(old/'fit_surface.py').read_text()
    if n==22:
        # For thin articulated mechanisms a signed occupancy on a soup of overlapping shell panels
        # is unreliable. Select the actual side by edge crossings in the independent validator.
        src=src.replace("shell=shell_geometry(meta) if row['cat']=='关节机构操作' else None","shell=None")
        src=src.replace('fr[::3]','fr[::2]').replace('add(n,d,.35,2.)','add(n,d,.45,3.2)')
    (d/'fit_surface.py').write_text(src)
    s=(run/'a1-contact-refit-v15/steady.py').read_text()
    s=s.replace("a=max(0,min(ev['b'],min(u for u,z in rs))-3);end=max(ev['end'],max(z for u,z in rs)+1)","a=max(0,min(u for u,z in rs)-5);end=min(N,max(z for u,z in rs)+7)")
    s=s.replace("np.linspace(ev['b'],ev['end']-1,6)","np.linspace(min(u for u,z in rs),max(z for u,z in rs),6)")
    (d/'steady.py').write_text(s)
    (d/'phase_blend.py').write_text((run/'a1-contact-refit-v13/phase_blend.py').read_text())
    (d/'sources.json').write_text(json.dumps(['a1-contact-refit-v'+str(i) for i in (11,12,13,15,21,22) if i<n]))
    planned={k:choose(k,n) for k in jobs if k!='heat_the_food_in_the_microwave'}
    (d/'keys.json').write_text(json.dumps(planned))
    with (d/'movie.log').open('w') as log:subprocess.Popen(['python3',d/'track.py'],stdout=log,stderr=log,start_new_session=True)
    def task(k):
        with (d/(k+'.run.log')).open('w') as log:
            for script in (method,'evaluate.py'):
                if subprocess.run(['bash',d/'offline.sh',d/script,k],stdout=log,stderr=log).returncode:return
    with ThreadPoolExecutor(7) as ex:list(ex.map(task,planned))
    (d/'fits-finished').touch()
for i,m in [(21,'steady.py'),(22,'fit_surface.py'),(23,'phase_blend.py')]:stage(i,m)

from pathlib import Path
import sys,subprocess,json,shutil
from concurrent.futures import ThreadPoolExecutor
seed=Path(__file__).resolve().parent;run=seed.parent;key='heat_the_food_in_the_microwave'
def make(n,source,shift=0):
    d=run/('a1-contact-refit-v'+str(n));d.mkdir(exist_ok=True)
    for name in ('metrics.py','grade.py','auditgeom.py','arms.py','polish.py','offline.sh','evaluate.py','full_oven.py','contact_sight.py'):
        shutil.copyfile(seed/name,d/name)
    s=(seed/'fit_surface.py').read_text()
    s=s.replace("native_unused","native_unused")
    s=s.replace("fr[::2]","fr").replace("np.arange(0,len(skin.coef),3)","np.arange(0,len(skin.coef),1)")
    s=s.replace("ev=prior_events[j];problems=ev['penetr']+housing[j].get('ranges',[])","""ev=prior_events[j];problems=ev['penetr']+housing[j].get('ranges',[])
            if side=='R':problems=problems+read(dr/'whole-episode.json')['R']['shallow_crossings']+[[105,119],[207,240]]""")
    s=s.replace("add(n,d,1.05,4.5)","add(n,d,1.45,5.5)")
    s=s.replace("if d[i]>2.4:","if d[i]>2.3:").replace("(2.4-d[i])*1.2","(2.3-d[i])*1.2")
    s=s.replace("if side=='L' and k=='heat_the_food_in_the_microwave':","if side=='L' and k=='heat_the_food_in_the_microwave':")
    s=s.replace("        for l,chain in enumerate(digits):","""        if side=='R':
            Q[:,6:]=gaussian_filter1d(Q[:,6:],2.3,axis=0,mode='nearest')
        for l,chain in enumerate(digits):""")
    if shift:
        s=s.replace("        Q=np.zeros((N,11))","""        Q=np.zeros((N,11))
        if side=='R':
            # Move the pinch toward the exposed end of the sausage in its material coordinates.
            e=next(e for e in row['config']['interaction_windows'] if e.get('link')=='food')
            _,it=surface(geom,e);T=np.linalg.inv(it);mat=Usd.Stage.Open(meta['stage']);prim=mat.GetPrimAtPath('/World/Food/Aligned')
            tri=triangles(prim).reshape(-1,3);M=it[116]@np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(116)).T
            p=tri@M[:3,:3].T+M[:3,3];ax=np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0];axis=T[:,:3,:3]@ax
            if axis[116,1]<0:axis=-axis
            time=np.arange(N);w=np.clip((time-82)/27,0,1)*np.clip((283-time)/22,0,1);w=w*w*(3-2*w)
            delta=axis*SHIFT*w[:,None];reach(x,g,side,delta,g[:,wr,:3,:3]);src['local']=x.copy();g=fk(x,prior['parents'],src['world_transform'])""".replace('SHIFT',str(shift)))
        s=s.replace('[[105,119],[207,240]]','[[100,270]]')
    (d/'fit_surface.py').write_text(s);(d/'keys.json').write_text(json.dumps({key:source.name}))
    with (d/'micro.log').open('w') as f:
        for script in ('fit_surface.py','evaluate.py','full_oven.py','contact_sight.py'):
            subprocess.run(['bash',d/'offline.sh',d/script,key],stdout=f,stderr=f,cwd=d,check=True)
    return d
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:outputs=list(ex.map(lambda t:make(t[0],seed,t[1]),[(24,0),(25,.019)]))

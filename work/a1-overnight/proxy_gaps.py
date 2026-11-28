"""Measure the actual passive collision hull distances at the declared native hand commands."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-all-grasps'))
from passive_local import module
B=Path.home()/'Documents/Codex/artifacts/a1-overnight'
def quat(rot):return Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
def assign(m,d,name,p,R):
    adr=m.jnt_qposadr[m.body(name).jntadr[0]];d.qpos[adr:adr+3]=p;d.qpos[adr+3:adr+7]=quat(R)
def nearest(m,d,bones):
    objects=np.where(m.geom_contype==1)[0];out=[]
    for nm in bones:
        g=m.geom(nm).id;dist=.3;pt=np.zeros(6)
        for oi in objects:
            tmp=np.empty(6);dd=mj.mj_geomDistance(m,d,g,oi,dist,tmp)
            if dd<dist:dist=dd;pt=tmp
        dv=pt[3:]-pt[:3];nn=np.linalg.norm(dv);direction=dv/max(1.e-9,nn)*np.sign(dist)
        out.append((dist,pt[:3],direction))
    return out
def sample(m,d,bones,z,v,start,end):
    selected=[nm for nm in bones if nm.endswith(('2','3','Hand'))];res=[]
    for f in np.unique(np.linspace(int(z['b']),int(z['e'])-1,19,dtype=int)):
        T=z['T'][f];assign(m,d,'object',T[:3,3],T[:3,:3])
        for nm in bones:assign(m,d,nm,z[v+'_pos_'+nm][f],z[v+'_rot_'+nm][f])
        mj.mj_forward(m,d);data=nearest(m,d,selected)
        res.append(dict(frame=int(f),gap_mm={nm:round(float(dd)*1000,3) for nm,(dd,p,n) in zip(selected,data)}))
    return res
def run(p):
    z=dict(np.load(p));meta=json.loads(p.with_name('meta.json').read_text());result=module.simulate(z,stage='hold',inspect_geometry=sample);p.with_name('proxy_gaps.json').write_text(json.dumps(dict(meta=meta,distances=result)))
    q=result[len(result)//2]['gap_mm'];print(p.parent.name,{k:round(v,2) for k,v in q.items() if k.endswith('3')},flush=True)
if __name__=='__main__':
    paths=list(B.glob('airborne/*/*/*/probe.npz'))+list(B.glob('passive/*/*/probe.npz'))
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,[p for p in paths if not p.with_name('proxy_gaps.json').exists()]))

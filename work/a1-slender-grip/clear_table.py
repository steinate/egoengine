"""Keep free-hand transitions above the measured finite table; contact-window poses are pinned."""
from contact_gaps import native_mats,native_params
from audit import Skin,fk
from transport import sha
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from pathlib import Path
import numpy as np,json,sys

def run(root,k):
 cache=root/'a1-slender-grip';p=cache/'final'/k;cfg=json.loads((p/'config.json').read_text())
 z=dict(np.load(p/'worker.npz'));h=np.load(root/'a1-renderpeople-sample/prior.npz')
 corners=np.array(json.loads((root/'a1-camera-release/tables.json').read_text())[k]['corners'])
 center=corners.mean(0);edge=np.diff(corners[:3],axis=0);axes=(edge/np.linalg.norm(edge,axis=1)[:,None]).T
 half=np.ptp((corners-center)@axes,axis=0)/2
 inputs=json.loads((root/'a1-camera-release/release/final'/k/'config.json').read_text())
 for side in {ev['source']['side'] for ev in cfg['events']}:
    sk=Skin(cache/f'a1-slender-grip/skin-{side}.npz',h,side);local=z['local']
    active=np.zeros(len(local),bool)
    for ev in inputs['interaction_windows']:
        if ev['side']==side:active[ev.get('begin',ev.get('start')):ev.get('end',ev.get('end_exclusive'))]=True
    g=fk(local,h['parents'],z['world_transform'])
    need=[]
    for f,gg in enumerate(g):
        v=sk.points(gg)*.001;out=(abs((v-center)@axes)-half).max(1)
        close=v[out<.002]
        if not len(close):need.append(0)
        elif active[f]:need.append(min(.0035,max(0,center[2]-.0007-close[:,2].min())))
        else:need.append(max(0,center[2]+.002-close[:,2].min()))
    need=np.asarray(need);raised=gaussian_filter1d(maximum_filter1d(need,9),1.5)
    raised=np.maximum(raised,need);raised[active]=np.minimum(.0035,raised[active])
    arm=[sk.names.index(side+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
    rest=h['rest'][arm,:3,:3];torso=h['parents'][arm[0]]
    lo=np.array([-.15,-.4,-2.7,-2.7,-2.7,.1,-1.65,-.4,-.85]);hi=np.array([.65,.4,2.7,2.7,2.7,2.45,1.65,.4,.85])
    for f in np.flatnonzero(raised>.00008):
        target=g[f,arm[-1]].copy();target[2,3]+=raised[f]*1.04
        target=np.linalg.inv(g[f,torso])@target
        m=local[f,arm].astype(float);q0=native_params(m[:,:3,:3],rest).clip(lo+1e-8,hi-1e-8)
        offset=m[:,:3,:3]@native_mats(q0,rest).transpose(0,2,1)
        def residual(q):
            mats=offset@native_mats(q,rest);P=m[0,:3,3].copy();R=mats[0]
            for i in (1,2,3):P+=R@m[i,:3,3];R=R@mats[i]
            return np.r_[1000*(P-target[:3,3]),100*Rotation.from_matrix(R.T@target[:3,:3]).as_rotvec(),(q-q0)*3]
        q=least_squares(residual,q0,bounds=(lo,hi),max_nfev=28).x
        local[f,arm,:3,:3]=offset@native_mats(q,rest)
    print(k,side,round(1000*raised.max(),2),int((raised>.00008).sum()),flush=True)
 np.savez_compressed(p/'worker.npz',**z);cfg.update(worker=sha(p/'worker.npz'),clear_table_solver=sha(Path(__file__)))
 (p/'config.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
 for k in sys.argv[1:]:run(Path.home()/'Documents/Codex/artifacts',k)

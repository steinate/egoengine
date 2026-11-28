"""Rank right-hand cheese grips with the official SPIDER sampler and an undriven MuJoCo slice."""
from sandwich_pinch import *
import multiprocessing as mp
import subprocess
sys.path.insert(0,str(here.parent/'a1-slice-pinch'))
from pad_probe import measure
rig=dict(rig)
s='R';j=1;ev=next(x.copy() for x in recipe if x['side']==s)
f=ev['contact_frame'];dirfood=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/ev['object']
seed=dict(np.load(out/'first/R.npz'));reference_pose=dict(np.load(out/'first/worker.npz'))
def modify(u):
    c={k:v.copy() for k,v in seed.items()};v=np.clip(u,-2.8,2.8);M=c['M'];M[:3,3]+=np.array([v[0]*.007,v[1]*.0008,-.012+v[2]*.008]);ids=finger_bones(s)
    shape=c['shape'];th=ids[0];vec=matrot(tr(rest[th,:3,:3])@shape[0])
    vec[0]+=v[3:6]*.17;shape[0]=rest[th,:3,:3]@mats(clipped(vec,np.deg2rad([67.8,54.8,64.8])[:,None]))
    flex=angles(reference_pose['local'][f:f+1],rest,names,s)[0];flex[:,1]=np.clip(flex[:,1]+v[6]*5,.1,84.8);flex[:,2]=np.clip(flex[:,2]+v[7]*5,.1,64.8)
    for i in (1,2):shape[1:,i]=rest[ids[1:,i],:3,:3]@axisrot([0,0,1],np.deg2rad(flex[:,i]))
    return c
def evaluate(u):
    cfg=modify(np.asarray(u));N=75;ix=np.arange(f,f+N);ff=fields[j];x=reference_pose['local'][ix].copy();ids=finger_bones(s);x[:,ids,:3,:3]=cfg['shape'];g=fk(x,parents,world);g[:,:,:3,3]+=mv(ff.T[ix,:3,:3],cfg['M'][:3,3]-seed['M'][:3,3])[:,None,:]
    sk=skins[s];sd=ff.query(whole_skin(g[::7],sk),ix[::7]);depth=max(0,-sd.min()*1000)
    if hits_all(g[:1],sk)[0] or depth>4.5:return -200-depth,None
    T=ff.T[f];vv=(sk.points(g[0])-T[:3,3]*1000)@T[:3,:3];params=dict(ev,distal_targets_mm=vv[cfg['indices']].reshape(5,6,3).mean(1).tolist())
    try:r=measure(reference_pose,dirfood,params,rig,s,4.5,g_override=g,feedback=True)
    except RuntimeError:return -180,None
    return -min(130,r['max_error_mm']*.022+r['max_angle_deg']*.26)-65*(1-r['load_contact_frames']/N)-max(0,depth-2),r
if __name__=='__main__':
    cmd=['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 7129']
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True);runs=[]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        for line in proc.stdout:
            if line.startswith('SAMPLES '):
                samples=json.loads(line[8:]);scores=[]
                for u,(sc,r) in zip(samples,pool.map(evaluate,samples)):runs.append((sc,u,r));scores.append(sc)
                proc.stdin.write(json.dumps(scores)+'\n');proc.stdin.flush();print(max(runs,key=lambda r:r[0]),flush=True)
    assert proc.wait()==0;(out/'spider-load-search.json').write_text(json.dumps(runs))

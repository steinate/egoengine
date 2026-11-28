"""Longer-horizon control sampling on physically supported objects; a free object has no actuator."""
from linked_sampling import *
class MPC(Sampler):
    def search(self,seed):
        n=self.nt;ns=len(self.sides);cen=np.zeros((ns,13));sc=np.tile(np.r_[np.deg2rad([20,23,23,22,19,20,20]),.009,.009,.009,np.deg2rad([8,8,8])],(ns,1))
        initial=self.state;windows=[];params=[];hist=[];step=10;horizon=42;old=None
        for start in range(0,n,step):
            end=min(n,start+step);r=min(n,start+horizon);anchor=cen.copy();pool=[cen];up=1.5 if start==0 else .65
            for epoch in range(4):
                draw=qmc.Sobol(ns*13,scramble=True,seed=seed+19*start+epoch).random_base2(6).reshape(-1,ns,13)*2-1
                ps=np.stack([pool[i%len(pool)]+draw[i]*sc*(.83**epoch) for i in range(len(draw))]);ps[:len(pool)]=pool;ps=np.clip(ps,anchor-sc*up,anchor+sc*up);ps=np.clip(ps,-2*sc,2*sc)
                d,ang,_=self.launch(ps,start,r,initial,old)
                # Dense cost penalizes twists about the object's own axis even when COM remains in place.
                score=np.mean(np.log1p(d/8)*8,axis=1)+.24*np.minimum(d.max(1),320)+1.55*ang.mean(1)+1.0*ang.max(1)+np.maximum(0,ang.max(1)-15)*1.8+np.mean(((ps-anchor)/sc)**2,axis=(1,2))*9
                rank=np.argsort(score)[:5];pool=[ps[i] for i in rank];cen=pool[0]
            dp,da,states=self.launch(cen[None],start,end,initial,old);initial=states[0,-1].copy();windows.append([start,end]);params.append(cen.tolist());hist.append([np.min(score),dp.max(),da.max()]);old=cen[None].copy()
            if dp.max()>150 or da.max()>110:
                if end<n:windows.append([end,n]);params.append(cen.tolist())
                break
        return dict(spans=windows,parameters=params,iteration_scores=hist)
def test(p):
    try:
        r=LinkedRig(p);m=r.meta;out=ART/'linked_mpc'/m['variant']/m['key']/str(m['event']);out.mkdir(exist_ok=True,parents=True);solver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if (out/'trial.json').exists() and json.loads((out/'trial.json').read_text()).get('solver')==solver:return
        best=None
        for seed in (974,1171):
            eng=MPC(r);policy=eng.search(seed);nom,rot=eng.evaluate(None,policy);weak=MPC(r,.45);lo,_=weak.evaluate(None,policy);cost=max(nom['max_error_mm']/25,nom['max_angle_deg']/20,lo['max_error_mm']/25,lo['max_angle_deg']/20)
            if best is None or cost<best[0]:best=cost,policy,nom,lo,rot
            if nom['passed'] and lo['passed']:break
        _,policy,nom,lo,rot=best;mask=eng.m.geom_contype==2;eng.m.geom_contype[mask]=0;eng.m.geom_conaffinity[mask]=0;null,_=eng.evaluate(None,policy);np.savez_compressed(out/'executed.npz',local_R=rot,bone_ids=r.bones,frame=np.arange(r.a,r.b))
        result=dict(**m,solver=solver,command=policy,nominal=nom,sensitivity=lo,no_hand=null,mass_kg=r.mass,authored_mass=r.source_mass)
        (out/'trial.json').write_text(json.dumps(result));print(m['key'],m['event'],nom['passed'],nom['max_error_mm'],nom['max_angle_deg'],lo['passed'],flush=True)
    except Exception:print(p,traceback.format_exc(),flush=True)
if __name__=='__main__':
    options={}
    for f in ART.glob('linked_sampling/*/*/*/trial.json'):
        q=json.loads(f.read_text());k=q['key'],q['object'],tuple(q['frames']);v=q['nominal']['max_error_mm']
        if v<1300:options[k]=ART/'airborne'/q['variant']/q['key']/str(q['event'])/'probe.npz'
    with ProcessPoolExecutor(2) as ex:list(ex.map(test,options.values()))

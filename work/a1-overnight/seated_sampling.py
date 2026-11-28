"""Sample initial loaded grasps with compliant fingers, release the object, and track it on gravity alone."""
from linked_sampling import *
class Seats(Sampler):
    def __init__(self,r,mu=.65):
        super().__init__(r,mu);self.r=r
        # Equality is present only during preloading. The carry model above has neither equality nor object actuator.
        xml=ET.fromstring(ET.tostring(self.xml));eq=E(xml,'equality');E(eq,'weld',body1='object',active='true',solref='.002 1',solimp='.99 .999 .0001')
        self.loaded=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));self.loaded.geom_friction[:,0]=mu;self.loaded.opt.gravity[:]=0;self.ld=[mj.MjData(self.loaded) for _ in self.ds];self.sp=np.tile(np.r_[np.deg2rad([43,52,52,50,49,37,37]),.021,.021,.021,np.deg2rad([19,19,19])],(len(r.sides),1))
    def warm(self,pars):
        zero=np.zeros_like(pars);a=self.controls(pars,0,1)[:,0];base=self.controls(zero,0,1)[:,0];cap=self.m.nu+self.m.nmocap*3
        alpha=np.clip(np.arange(82)/42,0,1);alpha=alpha**2*(3-2*alpha)
        ctl=base[:,None]+alpha[None,:,None]*(a-base)[:,None]
        for s in range(self.m.nmocap):
            qr=ctl[:,:,cap+4*s:cap+4*(s+1)];qr/=np.linalg.norm(qr,axis=2,keepdims=True)
        m=self.loaded;state=self.state.copy();d=self.ld[0];mj.mj_setState(m,d,state,mj.mjtState.mjSTATE_FULLPHYSICS);d.qvel[:]=0;mj.mj_getState(m,d,state,mj.mjtState.mjSTATE_FULLPHYSICS)
        hist,_=self.pool.rollout(m,self.ld,state,ctl,control_spec=int(self.layout));initial=hist[:,-1].copy()
        initial[:,1:8]=self.state[1:8];initial[:,1+m.nq:7+m.nq]=self.state[1+m.nq:7+m.nq];return initial
    def run(self,pars,n,record=False):
        init=self.warm(pars);d,a,h=self.launch(pars,0,n,init)
        return d,a,h,init
    def search_one(self):
        rng=594+self.r.meta['event'];top=[np.zeros_like(self.sp)];history=[];n=min(self.nt,14)
        for i in range(4):
            samples=qmc.Sobol(self.sp.size,scramble=True,seed=rng+i).random_base2(7).reshape(-1,*self.sp.shape)*2-1
            ps=np.stack([top[j%len(top)]+s*self.sp*(.62**i) for j,s in enumerate(samples)]);ps[:len(top)]=top;ps=np.clip(ps,-self.sp*1.6,self.sp*1.6);metrics=[]
            for group in np.array_split(ps,8):
                d,a,h,initial=self.run(group,n);loss=np.minimum(d,150).mean(1)*.6+.2*np.minimum(400,d[:,-1])+.55*a.mean(1)+.3*a[:,-1]+.2*np.mean((group/self.sp)**2,axis=(1,2));metrics.extend(loss)
            rank=np.argsort(metrics)[:6];top=[ps[j] for j in rank];history.append(float(metrics[rank[0]]))
        out=[]
        for p in top:
            dp,ang,st,initial=self.run(p[None],self.nt);v=np.max(dp)+.64*np.max(ang);out.append((v,p,dp,ang,st,initial))
        return min(out,key=lambda x:x[0]),history
    def evaluate_curve(self,p,init):
        # evaluate() reuses the scored seated state and independently recounts real normal-force-carrying contacts.
        self.state=init.reshape(-1).copy();return self.evaluate(None,dict(parameters=[p.tolist()],spans=[[0,self.nt]]))
def job(f):
    try:
        meta=json.loads(f.read_text());r=LinkedRig(ART/'airborne'/meta['variant']/meta['key']/str(meta['event'])/'probe.npz');dst=ART/'seated_sampling'/meta['variant']/meta['key']/str(meta['event']);dst.mkdir(parents=True,exist_ok=True)
        sig=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();dest=dst/'trial.json'
        if dest.exists() and json.loads(dest.read_text()).get('solver')==sig:return
        ee=Seats(r);best,hist=ee.search_one();_,p,_,_,_,init=best;nom,rot=ee.evaluate_curve(p,init);weak=Seats(r,.45);lo,_=weak.evaluate_curve(p,weak.warm(p[None]));mask=ee.m.geom_contype==2;ee.m.geom_contype[mask]=0;ee.m.geom_conaffinity[mask]=0;null,_=ee.evaluate_curve(p,init)
        np.savez_compressed(dst/'executed.npz',local_R=rot,bone_ids=r.bones,frame=np.arange(r.a,r.b),initial=init[0],parameters=p)
        dest.write_text(json.dumps(dict(**r.meta,solver=sig,method='82 substeps of compliant seating at recorded pose before free release, fixed initial measured twist, no object actuation during airborne interval',params=p.tolist(),nominal=nom,sensitivity=lo,no_hand=null,search_progress=hist,mass_kg=r.mass,authored_mass=r.source_mass)))
        print(meta['key'],meta['event'],nom['passed'],round(nom['max_error_mm'],1),round(nom['max_angle_deg'],1),lo['passed'],flush=True)
    except Exception:print(f,traceback.format_exc(),flush=True)
if __name__=='__main__':
    files=list(ART.glob('linked_sampling/*/*/*/trial.json'));files.sort(key=lambda f:f.parent.parent.name not in ['single_pick_right_arm','recovery_pick_objects_right_arm','stack_the_boxes_left_right'])
    with ProcessPoolExecutor(3) as ex:list(ex.map(job,files))

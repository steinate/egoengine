"""Sample smooth native finger and palm controls in parallel on an unpowered object with a connected Worker hand."""
from linked_hand import *
from mujoco import rollout
from scipy.stats import qmc
from scipy.ndimage import gaussian_filter1d
import os,traceback
class Sampler:
    def __init__(self,rig,mu=.65):
        self.rig=rig;self.xml=ET.fromstring(rig.xml);act=E(self.xml,'actuator')
        for tag in rig.tags:
            for i in range(3):
                ef=.34 if tag.endswith('1') else .21;E(act,'position',joint=tag,gear=vec(np.eye(3)[i]),kp='1.15',kv='.023',forcelimited='true',forcerange=vec([-ef,ef]))
        self.m=m=mj.MjModel.from_xml_string(ET.tostring(self.xml,encoding='unicode'));m.geom_friction[:,0]=mu;self.ds=[mj.MjData(m) for _ in range(3)];self.layout=mj.mjtState.mjSTATE_CTRL|mj.mjtState.mjSTATE_MOCAP_POS|mj.mjtState.mjSTATE_MOCAP_QUAT
        d=self.ds[0];d.qpos[rig.qidx]=quat(rig.rest.transpose(0,2,1)@rig.native[0]);d.qvel[:6]=twist(rig.T);d.qvel[rig.didx]=R.from_matrix(rig.native[0].transpose(0,2,1)@rig.native[1]).as_rotvec()*30
        self.state=np.empty(mj.mj_stateSize(m,mj.mjtState.mjSTATE_FULLPHYSICS));mj.mj_getState(m,d,self.state,mj.mjtState.mjSTATE_FULLPHYSICS)
        self.base=rig.rest.transpose(0,2,1)@rig.native;self.nt=len(rig.T)
        self.local=R.from_matrix(self.base.reshape(-1,3,3)).as_rotvec().reshape(self.nt,-1,3)
        self.ow=rig.T[:,:3,3];self.oq=R.from_matrix(rig.T[:,:3,:3]).as_quat()
        self.hand=[rig.gs[:,j] for j in rig.palms.values()];self.v=np.array([quat(h[:,:3,:3]) for h in self.hand]).transpose(1,0,2)
        self.pos=np.stack([h[:,:3,3] for h in self.hand],axis=1)
        for i in range(1,self.nt):
            signs=np.where((self.v[i]*self.v[i-1]).sum(1)<0,-1.,1.)
            self.v[i]*=signs[:,None]
        self.sides=rig.sides;self.lookup=[(self.sides.index(n[0]),next(i for i,q in enumerate(DIGITS) if q in n),int(n[-1])) for n in rig.tags];self.pool=rollout.Rollout(nthread=len(self.ds))
    def controls(self,params,start,end,previous=None):
        rig=self.rig;idx=np.arange(start,end);n=len(params);k=end-start;out=np.broadcast_to(self.local[idx],(n,k,*self.local.shape[1:])).copy()
        # Each side has its own anatomical grasp controls. Offsets are in the original material frame.
        pos=np.broadcast_to(self.pos[idx],(n,k,len(self.hand),3)).copy();quat0=np.broadcast_to(self.v[idx],(n,k,len(self.hand),4)).copy()
        alpha=np.ones(k)
        if previous is not None:
            u0=np.clip((np.arange(k)+1)/5,0,1);alpha=u0*u0*(3-2*u0)
        else:previous=params
        command=previous[:,None]+alpha[None,:,None,None]*(params[:,None]-previous[:,None])
        for si,side in enumerate(self.sides):
            val=command[:,:,si];sgn=1 if side=='R' else -1;u=val[:,:,:5];tr=val[:,:,7:10]
            for ib,(s0,d,j) in enumerate(self.lookup):
                if si!=s0:continue
                out[:,:,ib,2]+=sgn*u[:,:,d]*[.45,1,.7][j-1]
                if j==1 and d==0:
                    out[:,:,ib,0]+=val[:,:,5];out[:,:,ib,1]+=val[:,:,6]
            pos[:,:,si]+=np.einsum('kij,bkj->bki',rig.T[idx,:3,:3],tr)
            if params.shape[-1]>10:
                rv=np.einsum('kij,bkj->bki',rig.T[idx,:3,:3],val[:,:,10:13]);rot=R.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(n,k,3,3);origin=rig.T[idx,:3,3]
                base=quat0[:,:,si];tmpq=R.from_quat(base[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(n,k,3,3);rotated=quat((rot@tmpq).reshape(-1,3,3)).reshape(n,k,4)
                rotated*=np.where((rotated*base).sum(2)<0,-1.,1.)[:,:,None];quat0[:,:,si]=rotated
                pos[:,:,si]=origin+(rot@(pos[:,:,si]-origin)[...,None])[...,0]
        return np.concatenate((out.reshape(n,k,-1),pos.reshape(n,k,-1),quat0.reshape(n,k,-1)),axis=2)
    def launch(self,pars,start,end,init=None,previous=None):
        action=self.controls(pars,start,end,previous);ctl=np.repeat(action,self.rig.sub,axis=1)
        # Interpolate controls, including adjacent frames. Quaternion signs follow the source hemisphere.
        if end-start>1:
            grad=np.diff(action,axis=1);blend=np.arange(self.rig.sub)/self.rig.sub
            ctl[:,:-self.rig.sub]+= (grad[:,:,None]*blend[None,None,:,None]).reshape(len(pars),-1,action.shape[-1])
        cap=self.m.nu+self.m.nmocap*3
        for si in range(self.m.nmocap):
            q=ctl[:,:,cap+4*si:cap+4*(si+1)];q/=np.maximum(1e-8,np.linalg.norm(q,axis=-1,keepdims=True))
        initial=self.state if init is None else init
        states,_=self.pool.rollout(self.m,self.ds,initial,ctl,control_spec=int(self.layout));sub=self.rig.sub
        startstate=np.broadcast_to(initial,(len(pars),len(self.state)))
        at=np.concatenate([startstate[:,None,:],states[:,sub-1::sub]],axis=1);n=end-start;actual=at[:,:n,1:8];pos=1000*np.linalg.norm(actual[:,:,:3]-self.ow[start:end],axis=2)
        mat=actual[:,:,3:7][:,:,[1,2,3,0]];angles=np.rad2deg(2*np.arccos(np.clip(abs((mat*self.oq[start:end]).sum(2)),0,1)))
        return pos,angles,at
    def evaluate(self,controls,source):
        z=self.rig;n=self.nt;close=source['parameters'];best=[];init=self.state
        data=[];rot=[];err=[];angs=[]
        prev=None
        for j,span in enumerate(source['spans']):
            a,b=span;pr=np.array(close[j]).reshape(1,len(self.sides),-1);dp,aa,st=self.launch(pr,a,b,init,prev);prev=pr;init=st[0,-1]
            err.extend(dp[0]);angs.extend(aa[0]);q=st[0,:b-a,1:1+self.m.nq][:,z.qidx];rot.extend(z.rest@R.from_quat(q[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(q),len(z.bones),3,3));data.extend(st[0,:b-a])
        # Read actual contacts at the same original timestamps using the saved generalized state.
        d=self.ds[0];hits=[];per=[];peak=0.;actual=np.asarray(data);startpar=np.zeros((1,len(self.sides),10));ii=0;curves=[]
        prev=None
        for bnd,p in zip(source['spans'],source['parameters']):
            par=np.array(p)[None];ac=self.controls(par,*bnd,previous=prev)[0];prev=par
            for vec0 in ac:
                mj.mj_setState(self.m,d,actual[ii],mj.mjtState.mjSTATE_FULLPHYSICS);mj.mj_setState(self.m,d,vec0,self.layout);mj.mj_forward(self.m,d);finger=set()
                for j in range(d.ncon):
                    c=d.contact[j]
                    if {self.m.geom_contype[c.geom1],self.m.geom_contype[c.geom2]}!={1,2}:continue
                    f=np.zeros(6);mj.mj_contactForce(self.m,d,j,f);peak=max(peak,f[0]);g=c.geom1 if self.m.geom_contype[c.geom1]==2 else c.geom2
                    if f[0]>.01:finger.add(self.m.geom(g).name)
                hits.append(bool(finger));per.append(sorted(finger));ii+=1
        return dict(passed=bool(max(err)<25 and max(angs)<20 and np.mean(hits)>.95),peak_normal_N=float(peak),max_error_mm=float(max(err)),max_angle_deg=float(max(angs)),contact_fraction=float(np.mean(hits)),contacts=per),np.stack(rot)
    def search(self,seed):
        n=self.nt;ns=len(self.sides);gen=np.random.default_rng(seed);cen=np.zeros((ns,10));scales=np.tile(np.r_[np.deg2rad([14,18,17,16,14,13,13]),.006,.006,.006],(ns,1));initial=self.state;windows=[];bestval=[];hist=[];params=[]
        for start in range(0,n,12):
            end=min(n,start+12);horizon=min(n,start+26);anchor=cen.copy();allp=[];sig=scales.copy()
            for it in range(3):
                draws=qmc.Sobol(ns*10,scramble=True,seed=seed+start+it).random_base2(5).reshape(32,ns,10)*2-1
                p=cen+sig*draws;p[0]=anchor;p[1]=cen
                maxstep=1.25*scales if start==0 else .55*scales
                p=np.clip(p,anchor-maxstep,anchor+maxstep);p=np.clip(p,-2.6*scales,2.6*scales);pos,ang,_=self.launch(p,start,horizon,initial,anchor[None]);step=np.mean(((p-anchor)/scales)**2,axis=(1,2));cost=np.mean(np.minimum(pos,180),axis=1)*.6+np.minimum(pos.max(1),450)*.26+ang.mean(1)*.32+ang.max(1)*.14+step*3
                ranks=np.argsort(cost)[:5];allp.extend((float(cost[i]),p[i].copy()) for i in ranks);cen=p[ranks].mean(0);sig=np.maximum(sig*.18,np.minimum(sig*.82,np.std(p[ranks],axis=0)*1.5))
            val,cen=min(allp,key=lambda v:v[0]);dp,da,states=self.launch(cen[None],start,end,initial,anchor[None]);initial=states[0,-1].copy();windows.append([start,end]);params.append(cen.tolist());hist.append([val,dp.max(),da.max()])
            if max(dp[0])>160 or max(da[0])>125:
                if end<n:windows.append([end,n]);params.append(cen.tolist())
                break
        return dict(spans=windows,parameters=params,iteration_scores=hist)
def runjob(p):
    try:
        rig=LinkedRig(p);m=rig.meta;dest=ART/'linked_sampling'/m['variant']/m['key']/str(m['event']);dest.mkdir(parents=True,exist_ok=True)
        out=dest/'trial.json';solhash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if out.is_file() and json.loads(out.read_text()).get('solver')==solhash:return
        engine=Sampler(rig);trial=engine.search(517+m['event']);result,rot=engine.evaluate(None,trial)
        weak=Sampler(rig,.45);other,_=weak.evaluate(None,trial)
        mask=engine.m.geom_contype==2;engine.m.geom_contype[mask]=0;engine.m.geom_conaffinity[mask]=0
        cold,_=engine.evaluate(None,trial)
        np.savez_compressed(dest/'executed.npz',local_R=rot,bone_ids=rig.bones,frame=np.arange(rig.a,rig.b));data=dict(**m,solver=solhash,setup='12-frame receding horizon, 26-frame prediction, 3x32 action draws per window; torque-clamped serial ball-joint Worker hand; object free, original initial velocity',mass_kg=rig.mass,authored_mass=rig.source_mass,command=trial,nominal=result,sensitivity=other,no_hand=cold);out.write_text(json.dumps(data));print(m['key'],m['event'],result['passed'],round(result['max_error_mm'],2),round(result['max_angle_deg'],2),result['contact_fraction'],flush=True)
    except Exception:print(p,traceback.format_exc(),flush=True)
if __name__=='__main__':
    cases={};unique=set()
    for f in ART.glob('linked_hand/*/*/*/result.json'):
        m=json.loads(f.read_text());z=m['selected'];ident=m['key'],m['object'],tuple(m['frames'])
        if ident in unique:continue
        unique.add(ident);p=ART/'airborne'/m['variant']/m['key']/str(m['event'])/'probe.npz';cases[p]=z['max_carry_error_mm']
    with ProcessPoolExecutor(2) as ex:list(ex.map(runjob,sorted(cases,key=cases.get)))

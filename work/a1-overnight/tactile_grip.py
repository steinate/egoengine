"""Hold from actual distal-pad anchors using bounded joint torques and object-relative opposition targets."""
from linked_hand import *
from scipy.spatial import cKDTree
from itertools import product
import traceback

def unit(x):
    return x/np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))

def shell(z):
    rng=np.random.default_rng(97);parts=[z[n] for n in z if n.startswith('obj_')];hulls=[ConvexHull(v) for v in parts];cloud=[];norm=[]
    for j,(vertices,h) in enumerate(zip(parts,hulls)):
        faces=vertices[h.simplices];area=np.linalg.norm(np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0]),axis=1)
        sel=rng.choice(len(area),max(180,min(9000,int(area.sum()*130000))),p=area/area.sum());u=rng.random((len(sel),2));uv=np.where(u.sum(1,keepdims=True)>1,1-u,u)
        p=faces[sel,0]+(faces[sel,1]-faces[sel,0])*uv[:,:1]+(faces[sel,2]-faces[sel,0])*uv[:,1:]
        exposed=np.ones(len(p),bool)
        for i,hh in enumerate(hulls):
            if i!=j:exposed&=(p@hh.equations[:,:3].T+hh.equations[:,3]).max(1)>=-.0003
        cloud.extend(p[exposed]);norm.extend(h.equations[sel[exposed],:3])
    return np.stack(cloud),np.stack(norm)

class DistalPads:
    def __init__(self,rr,mode):
        z=np.load(rr.probe);self.r=rr;P,N=shell(z);t=rr.T[0];g=rr.gs[0];self.ids=[];goals=[];norm=[];local=[];self.s=[]
        for s in rr.sides:
            sk=rig(s);sw=sk.points(g)*.001;object_local=(sw-t[:3,3])@t[:3,:3]
            center=np.stack([object_local[a].mean(0) for a in sk.tip]);pinch=unit(center[0]-center[1:3].mean(0));mid=(P.min(0)+P.max(0))*.5
            # A fingertip can land on a different facet from its nominal nearest point. Thumb versus fingers must oppose.
            for j,digit in enumerate(DIGITS):
                target_normal=(pinch if j==0 else -pinch);pads=object_local[sk.tip[j]];closest=cKDTree(pads).query(P)[0];agree=N@target_normal
                axle=unit(center[j]-mid);radial=N@axle
                loss=closest+.018*np.maximum(0,.78-agree)+.010*np.maximum(0,.5-radial)
                if mode=='opposed':loss+=.048*np.maximum(0,.78-agree)
                if mode=='nearest':loss=closest+.006*np.maximum(0,.5-agree)
                i=loss.argmin();ip=sk.tip[j][np.linalg.norm(pads-P[i],axis=1).argmin()]
                tag=s+'_'+digit+'3';jnt=names.index(tag);self.ids.append(rr.model.body(tag).id)
                local.append((sw[ip]-g[jnt,:3,3])@g[jnt,:3,:3]);goals.append(P[i]);norm.append(N[i]);self.s.append(j)
        self.local=np.stack(local);self.anchors=np.stack(goals);self.norm=np.stack(norm)
    def run(self,preload,kp,force,friction,window=None,record=False,wrench=False):
        r=self.r;m=r.model;m.geom_friction[:,0]=friction;d=mj.MjData(m);nb=len(r.bones)
        d.qpos[r.qidx]=quat(r.rest.transpose(0,2,1)@r.native[0]);mj.mj_forward(m,d);d.qvel[:6]=twist(r.T)
        n=min(len(r.T),window or len(r.T));err=[];deg=[];contacts=[];mats=[];peak=0.
        lim=np.tile(np.array([.48,.34,.24]),nb//3)[:,None];jac=np.zeros((3,m.nv));jacrot=np.zeros_like(jac);eye=np.eye(3)
        if wrench:
            from scipy.optimize import lsq_linear
            bottom=self.norm;tan=unit(np.cross(bottom,np.eye(3)[np.abs(bottom).argmin(1)]));side=np.cross(bottom,tan);th=np.arange(6)*np.pi/3
            cones=-bottom[:,None,:]+.45*(np.cos(th)[None,:,None]*tan[:,None]+np.sin(th)[None,:,None]*side[:,None])
            com=m.body_ipos[m.body('object').id];lever=self.anchors-com;scale=max(.03,np.linalg.norm(lever,axis=1).mean());A=np.vstack((cones.reshape(-1,3).T,np.cross(lever[:,None,:]/scale,cones).reshape(-1,3).T))
            ridge=np.eye(A.shape[1])*.038;M=np.r_[A,ridge]
        for idx in range(-preload,(n-1)*r.sub+1):
            i=max(0,idx);f=min(i//r.sub,n-1);h=min(f+1,n-1);beta=(i%r.sub)/r.sub
            for s,(pos,ori) in r.roots.items():
                d.mocap_pos[r.hids[s]]=pos[i];d.mocap_quat[r.hids[s]]=ori[i]
            if idx<0:
                # Only seat compliant digits at a documented initial pose before complete release of all object drives.
                d.qpos[:7]=m.qpos0[:7];d.qvel[:6]=0.
            elif idx==0:d.qpos[:7]=m.qpos0[:7];d.qvel[:6]=twist(r.T)
            mj.mj_forward(m,d)
            T=r.T[f]*(1-beta)+r.T[h]*beta;desired=self.anchors@T[:3,:3].T+T[:3,3];out_n=self.norm@T[:3,:3].T
            mat=R.from_quat(d.qpos[r.qidx][:,[1,2,3,0]]).as_matrix();native=r.rest.transpose(0,2,1)@r.native[f];tau=cap(.58*R.from_matrix(mat.transpose(0,2,1)@native).as_rotvec()-.022*d.qvel[r.didx],lim*.8)
            if wrench and (i%r.sub==0 or idx==0):
                from scipy.optimize import nnls
                actual_R=R.from_quat(d.qpos[3:7][[1,2,3,0]]).as_matrix()
                disp=np.clip(T[:3,3]-d.qpos[:3],-.018,.018)
                omega=R.from_matrix(actual_R.T@r.T[f,:3,:3]).as_rotvec()
                desired_force=r.mass*(np.array([0.,0.,9.81])+270*disp-10*(d.qvel[:3]-twist(r.T[f:f+2] if f+1<len(r.T) else r.T[-2:])[:3]))
                desired_tau=m.body_inertia[m.body('object').id]*np.clip(100*omega-6*d.qvel[3:6],-50,50)
                y=np.r_[desired_force@T[:3,:3],desired_tau/scale,np.full(A.shape[1],.038*force/6)]
                weights=nnls(M,y,maxiter=len(y)*5)[0].reshape(len(self.ids),6)
                push=(weights[:,:,None]*cones).sum(1)
            for j,bid in enumerate(self.ids):
                actual=d.xpos[bid]+d.xmat[bid].reshape(3,3)@self.local[j];mj.mj_jac(m,d,jac,jacrot,actual,bid);fing=j%5
                demand=kp*(desired[j]-actual)-out_n[j]*force*(1.8 if fing==0 else .85 if fing<=2 else .5)
                if wrench:
                    offset=desired[j]-actual
                    demand=kp*(offset-.9*out_n[j]*(offset@out_n[j]))+push[j]@T[:3,:3].T
                demand=cap(demand,7.5)
                tau+=(jac[:,r.didx].transpose(1,2,0)@demand[:,None])[:,:,0]
            tau=cap(tau,lim);d.qfrc_applied[r.didx]=tau
            if idx>=0 and i%r.sub==0:
                dist=1000*np.linalg.norm(d.qpos[:3]-r.T[f,:3,3]);angle=2*np.rad2deg(np.arccos(np.clip(abs(d.qpos[3:7]@quat(r.T[f,:3,:3])),0,1)))
                err.append(dist);deg.append(angle);hit=False
                for j in range(d.ncon):
                    c=d.contact[j]
                    if {m.geom_contype[c.geom1],m.geom_contype[c.geom2]}!={1,2}:continue
                    v=np.zeros(6);mj.mj_contactForce(m,d,j,v);hit|=v[0]>.01;peak=max(peak,v[0])
                contacts.append(hit)
                if record:mats.append(r.rest@mat)
                if not record and (dist>110 or angle>90):break
            if i!=(n-1)*r.sub or idx<0:mj.mj_step(m,d)
        return dict(passed=bool(len(err)==n and max(err)<25 and max(deg)<20 and np.mean(contacts)>.95),frames_simulated=len(err),max_error_mm=float(max(err)),max_angle_deg=float(max(deg)),p95_error_mm=float(np.percentile(err,95)),contact_fraction=float(np.mean(contacts)),peak_contact_N=float(peak)),np.stack(mats) if mats else None

def search(path):
    try:
        rig0=LinkedRig(path);q=rig0.meta;dest=ART/'tactile_grip'/q['variant']/q['key']/str(q['event']);dest.mkdir(exist_ok=True,parents=True);ident=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if (dest/'trial.json').exists() and json.loads((dest/'trial.json').read_text())['solver']==ident:return
        history=[];phases={mode:DistalPads(rig0,mode) for mode in ['nearest','opposed','balanced']}
        def score(r):return r['max_error_mm']*.8+r['max_angle_deg']*.9-1.4*r['frames_simulated']-12*r['contact_fraction']
        for mode,kp,force,pre in product(phases,[115,420],[.45,1.5],[0,60]):
            res,_=phases[mode].run(pre,kp,force,.65,window=22);history.append((score(res),(mode,kp,force,pre),res))
        best=None
        for _,par,_ in sorted(history,key=lambda x:x[0])[:4]:
            mode,kp,force,pre=par;res,rot=phases[mode].run(pre,kp,force,.65,record=True);value=score(res)
            if best is None or value<best[0]:best=value,par,res,rot
        _,par,res,rot=best;mode,kp,force,pre=par;weak,_=phases[mode].run(pre,kp,force,.45,record=True)
        np.savez_compressed(dest/'executed.npz',local_R=rot,bone_ids=rig0.bones,frame=np.arange(rig0.a,rig0.b))
        rc=dict(**q,solver=ident,setup='torque limited distal-pad surface-normal impedance, initial constrained seating frames explicitly given; object unpowered throughout airborne motion',mass_kg=rig0.mass,authored_mass=rig0.source_mass,settings=par,preload_steps=pre,anchors=phases[mode].anchors.tolist(),normals=phases[mode].norm.tolist(),nominal=res,sensitivity=weak,initial_search=history)
        (dest/'trial.json').write_text(json.dumps(rc));print(q['key'],q['event'],pre,res['passed'],round(res['max_error_mm'],2),round(res['max_angle_deg'],1),flush=True)
    except Exception:print(str(path),traceback.format_exc(),flush=True)
if __name__=='__main__':
    ranked=[]
    for f in ART.glob('linked_sampling/*/*/*/trial.json'):
        q=json.loads(f.read_text());p=ART/'airborne'/q['variant']/q['key']/str(q['event'])/'probe.npz';ranked.append((q['frames'][1]-q['frames'][0],p))
    with ProcessPoolExecutor(4) as ex:list(ex.map(search,[p for n,p in sorted(ranked)]))

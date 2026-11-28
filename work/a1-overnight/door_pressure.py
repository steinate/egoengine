"""Passive closing by compressive native pads on either broad face of the actual moving leaf."""
from qualification import *
from material_grasp import material
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation as R
from functools import lru_cache
@lru_cache(12)
def geometry(k):
    m=specs[k]['input'];e=specs[k]['windows'][0];src=np.load(m['worker']);geo=Geometry(run,dict(m,key=k));T=material(geo,e,src);stage=Usd.Stage.Open(m['stage']);prim=stage.GetPrimAtPath('/World/Mechanism');xf=UsdGeom.Xformable(prim);root=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(len(T))]);static=root[0]@np.linalg.inv(root);L=static@T@np.linalg.inv(T[0]);rv=R.from_matrix(L[:,:3,:3]).as_rotvec();axis=unit(rv[np.argmax(np.linalg.norm(rv,axis=1))]);truth=np.unwrap(rv@axis);act=abs(truth)>.025
    p=read(Path(m['original'])/'scene-check.json')['object_matrix_max_abs'];leaf=next(n for n in p if '/contact_link' in n);node=stage.GetPrimAtPath(leaf);tri=triangles(node);M=np.asarray(UsdGeom.Xformable(node).ComputeLocalToWorldTransform(0)).T;P=tri.reshape(-1,3)@M[:3,:3].T+M[:3,3];mid=(P.min(0)+P.max(0))/2
    c=np.linalg.lstsq(np.vstack([(np.eye(3)-r) for r in L[act,:3,:3]]+[axis]),np.r_[L[act,:3,3].ravel(),mid@axis],rcond=None)[0];err=np.linalg.norm((L[:,:3,:3]@c[:,None])[:,:,0]+L[:,:3,3]-c,axis=1).max();assert err<.004,err
    radial=unit(mid-c-axis*((mid-c)@axis));Q=np.stack((radial,np.cross(axis,radial),axis),axis=1);P=(P-c)@Q;tree=objtree(P,np.arange(len(P)).reshape(-1,3));lo=P.min(0);hi=P.max(0);grid=[np.linspace(lo[j]-.002,hi[j]+.002,int(np.clip((hi[j]-lo[j])/.0015,70,380))) for j in [0,2]]
    X,Z=np.meshgrid(*grid,indexing='ij');fields=[]
    for sy,sign in ((lo[1]-.03,1),(hi[1]+.03,-1)):
        rays=np.c_[X.ravel(),np.full(X.size,sy),Z.ravel(),np.zeros(X.size),np.full(X.size,sign),np.zeros(X.size)]
        r=tree.cast_rays(tensor(rays),nthreads=2);dy=r['t_hit'].numpy();y=sy+dy*sign;nrm=r['primitive_normals'].numpy()
        y[(~np.isfinite(dy))|(abs(nrm[:,1])<.45)]=np.nan
        fields.append(RegularGridInterpolator(grid,y.reshape(X.shape),bounds_error=False,fill_value=np.nan))
    return e,truth,static,c,Q,fields,float(np.max(np.linalg.norm(P[:,:2],axis=1))),err
def simulate(P,surfaces,truth,a,b,w,mass,brake,with_hand):
    rate=0.;ang=0.;hist=[0.];contact=[];turning=[];peak=0.;normal_peak=0.;work=0.;positive_work=0.;dt=1/30/12
    for f in range(1,len(P)):
        hit=False;turn=False
        for j in range(1,13):
            pv=P[f-1]+(P[f]-P[f-1])*j/12;co,si=np.cos(ang),np.sin(ang);x=pv[:,:,0]*co+pv[:,:,1]*si;y=-pv[:,:,0]*si+pv[:,:,1]*co;coords=np.stack((x,pv[:,:,2]),axis=-1)
            yy0,yy1=[g(coords) for g in surfaces];d0=y-yy0;d1=yy1-y;side=d0<=d1
            gap=np.where(side,d0,d1);eligible=np.isfinite(gap)&(gap>-.0012)&(gap<.008)
            force=np.where(eligible,np.maximum(0.,gap+.0012),0.)*320
            strength=force.sum(1);force*=np.minimum(1.,4./np.maximum(strength,1.e-9))[:,None]
            torque=np.sum(force*x*np.where(side,1.,-1)) if with_hand else 0.
            normal=float(force.sum()) if with_hand else 0.
            peak=max(peak,abs(torque));normal_peak=max(normal,normal_peak);hit|=normal>.01;turn|=abs(torque)>.002;prior_rate=rate
            rate+=(torque-.026*rate)*dt/(mass*w*w/3);rate=np.sign(rate)*max(0.,abs(rate)-brake*dt/(mass*w*w/3));ang+=rate*dt
            increment=torque*(rate+prior_rate)*.5*dt;work+=increment;positive_work+=max(0.,increment)
        hist.append(ang);contact.append(hit);turning.append(turn)
    err=np.rad2deg(np.asarray(hist)-truth);moving=abs(np.diff(truth))>np.deg2rad(.1);cov=np.mean(np.asarray(contact)[moving]) if moving.any() else 0.;pre=max(abs(err[:a+1]));rmse=np.mean(err**2)**.5
    return dict(normal_peak_N=round(normal_peak,3),net_hand_work_J=round(float(work),6),positive_hand_work_J=round(float(positive_work),6),productive_torque_fraction=round(float(np.asarray(turning)[moving].mean()),3) if moving.any() else 0.,final_deg=round(float(np.rad2deg(ang)),2),signal_deg=round(float(np.rad2deg(truth[-1])),2),rmse_deg=round(float(rmse),2),precontact_peak_deg=round(float(pre),2),peak_torque_Nm=round(float(peak),3),contact_fraction=round(float(cov),3),passed=bool(work>=.85*brake*abs(ang) and moving.any() and np.asarray(turning)[moving].mean()>.85 and abs(err[-1])<8 and rmse<8 and pre<3 and cov>.85 and abs(truth[-1])>.015 and .65<ang/truth[-1]<1.35))
def measure(k,v):
    e,truth,S,c,Q,fields,w,err=geometry(k);z=np.load(worker_path(k,v));gs=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[e['side'][0].upper()];idx=[pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip];P=np.stack([sk.points(g)[idx]*.001 for g in gs]);P=((P@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q
    a=e['start'];b=e['end_exclusive'];trials={f'{mass}-{int(hand)}':simulate(P,fields,truth,a,b,w,mass,.012,hand) for mass,hand in ((.25,True),(.35,True),(.5,True),(.35,False))}
    out=HERE/'door_pressure'/v;out.mkdir(exist_ok=True,parents=True);(out/(k+'.json')).write_text(json.dumps(dict(key=k,worker=sha(worker_path(k,v)),solver_sha256=sha(__file__),trials=trials,axis_fit_max_mm=1000*err,reference='registered 1DOF hinge, 0.012 Nm Coulomb brake, normal compliance on the two exposed door faces, 1.2 mm pad layer, 4 N/digit; free hinge from frame 0')));return trials['0.35-1']
def safe(job):
    try:print(*job,measure(*job),flush=True)
    except Exception:(HERE/(job[0]+'-'+job[1]+'.door-pressure-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    jobs=[(k,v) for k in plan if k.startswith('close_the_microwave') for v in [plan[k]['variant'],'overnight_door_surface_slide','overnight_free_reach'] if worker_path(k,v).exists()]
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,jobs))

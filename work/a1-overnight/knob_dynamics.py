"""Passive one-DOF stove knob with native surface contacts and stick/slip pad friction."""
from qualification import *
from material_grasp import material
from mesh_parts import extract
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor

def normalize(v):
    return v/np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))

def rig(k):
    e=specs[k]['windows'][0];tri,T=extract(k,0);verts=tri.reshape(-1,3)
    st=Usd.Stage.Open(specs[k]['input']['stage']);root=UsdGeom.Xformable(st.GetPrimAtPath('/World/Mechanism'))
    world=np.stack([np.asarray(root.ComputeLocalToWorldTransform(i)).T for i in range(len(T))]);base=world@np.linalg.inv(world[0])
    T=np.linalg.solve(base,T);rel=np.linalg.inv(T[0])@T
    rot=R.from_matrix(rel[:,:3,:3]).as_rotvec()
    axis=normalize(rot[np.argmax(np.linalg.norm(rot,axis=1))]);truth=np.unwrap(rot@axis)
    active=np.abs(truth)>.06
    com=(verts.min(0)+verts.max(0))/2;c=np.linalg.lstsq(np.vstack([(np.eye(3)-m) for m in rel[active,:3,:3]]+[axis]),np.r_[rel[active,:3,3].ravel(),com@axis],rcond=None)[0]
    residual=np.max(np.linalg.norm((rel[:,:3,:3]@c[:,None])[:,:,0]+rel[:,:3,3]-c,axis=1))
    if residual>.004:raise ValueError('recorded link has appreciable non-hinge translation')
    rad=(verts-c)-np.outer((verts-c)@axis,axis);radius=float(np.quantile(np.linalg.norm(rad,axis=1),.985))
    if not .004<radius<.11:raise ValueError('moving component is not knob sized')
    low=verts.min(0)-.008;high=verts.max(0)+.008
    axes=[np.linspace(a,b,max(8,int(np.ceil((b-a)/.0009))+1)) for a,b in zip(low,high)]
    sc=objtree(verts,np.arange(len(verts)).reshape(-1,3));grid=np.stack(np.meshgrid(*axes,indexing='ij'),-1).astype('float32')
    sd=sc.compute_signed_distance(tensor(grid.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(grid.shape[:-1])
    field=np.stack([sd,*np.gradient(sd,*axes,edge_order=1)],-1)
    return e,truth,axis,c,radius,residual,np.linalg.inv(base@T[0]),RegularGridInterpolator(axes,field,bounds_error=False,fill_value=np.nan)

def run_trial(points,axis,c,radius,field,friction,loaded,mass=.055,area=None,slices=None):
    sub=10;dt=1/(30*sub);angle=omega=0.;pressure=0.;history=[0.];contacts=[];elastic=np.zeros(points.shape[1:]);prev_hit=np.zeros(len(elastic),bool)
    I=max(.000003,mass*radius**2*.65)
    if slices is None:slices=[slice(j,j+6) for j in range(0,len(points[0]),6)]
    stiffness=650 if area is None else area*4e7
    damp=.65 if area is None else area*4e4
    tangential=145 if area is None else area*9e6
    tdamp=.18 if area is None else area*1e4
    for f in range(1,len(points)):
        velocity=(points[f]-points[f-1])*30;hit=False
        for tick in range(1,sub+1):
            p=points[f-1]+velocity*(dt*tick);Q=R.from_rotvec(axis*angle).as_matrix();local=(p-c)@Q+c
            q=field(local);norm=normalize(np.nan_to_num(q[:,1:]))@Q.T;sd=np.nan_to_num(q[:,0],nan=1.)
            contact=(sd<.0012)&(np.linalg.norm(norm,axis=1)>.4)&loaded
            depth=np.clip(.0012-sd,0,.006);r=p-c;v=velocity-omega*np.cross(axis,r)
            vn=(v*norm).sum(1);vt=v-vn[:,None]*norm
            # Pad vertices share a single digit's force cap.
            normal=np.where(contact,np.clip(stiffness*depth-damp*vn,0,3.3),0.)
            elastic[~(contact&prev_hit)]=0;elastic+=vt*dt;elastic-=(elastic*norm).sum(1)[:,None]*norm
            ft=np.asarray(tangential)[...,None]*elastic+np.asarray(tdamp)[...,None]*vt;ff=friction*normal;mag=np.linalg.norm(ft,axis=1)
            ft*=np.minimum(1,ff/np.maximum(mag,1e-10))[:,None];elastic=np.where(contact[:,None],(ft-np.asarray(tdamp)[...,None]*vt)/np.asarray(tangential)[...,None],0.)
            force=-normal[:,None]*norm+ft
            for sl in slices:
                load=normal[sl].sum()
                if load>4.:force[sl]*=4./load
            tau=float(np.sum(np.cross(r,force)@axis));brake=.006
            om=(I*omega+dt*tau)/(I+.0015*dt)
            omega=np.sign(om)*max(0.,abs(om)-brake*dt/(I+.0015*dt));angle+=omega*dt
            hit|=bool(contact.any());prev_hit=contact
            pressure=max(pressure,max(min(4.,normal[sl].sum()) for sl in slices))
        contacts.append(hit);history.append(angle)
    return np.array(history),np.array(contacts),float(pressure)

def one(job):
    k,v=job;p=worker_path(k,v);out=HERE/'knobs'/v/(k+'.json')
    if not p.exists():return
    sig=sha(p);out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists() and read(out).get('worker')==sig:return
    e,truth,axis,c,radius,fiterr,M,field=rig(k);z=np.load(p);G=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[e['side'][0].upper()];a=e['start'];b=e['end_exclusive']
    # Fixed skin vertices are chosen across each distal pad using its coverage,
    # independent of knob motion and independent of current contact force.
    picks=[];ref=sk.points(G[(a+b)//2])
    for ids in sk.tip:
        qq=ref[ids];center=qq.mean(0);first=np.linalg.norm(qq-center,axis=1).argmin();idx=[first]
        while len(idx)<6:idx.append(np.linalg.norm(qq[:,None]-qq[idx],axis=2).min(1).argmax())
        picks.extend(ids[idx])
    points=np.array([sk.points(g)[picks]*.001 for g in G]);points=points@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3];results={}
    for mu,h in ((.65,True),(.45,True),(.65,False)):
        actual,hit,peak=run_trial(points,axis,c,radius,field,mu,h)
        moving=np.abs(np.diff(truth))>np.deg2rad(.12);frac=float(hit[moving].mean()) if moving.any() else 0
        err=np.rad2deg(actual-truth);results[str(mu)+'-hand'+str(int(h))]=dict(final_deg=round(float(np.rad2deg(actual[-1])),2),rmse_deg=round(float(np.sqrt(np.mean(err**2))),2),peak_normal_N=round(peak,2),moving_contact_fraction=round(frac,3),passed=bool(abs(err[-1])<8 and np.sqrt(np.mean(err**2))<8 and frac>.9))
    result=dict(key=k,worker=sig,variant=v,reference_deg=round(float(np.rad2deg(truth[-1])),2),center_m=c.tolist(),axis=axis.tolist(),hinge_fit_max_mm=round(fiterr*1000,2),radius_mm=round(radius*1000,2),mass_assumed_kg=.055,brake_assumed_Nm=.006,soft_pad_m=.0012,solver_sha256=sha(__file__),trials=results)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(out);print(k,v,results['0.65-hand1'],flush=True)
def safe(job):
    try:one(job)
    except Exception:(HERE/(job[0]+'.knob-trial-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    jobs=[]
    for k,row in plan.items():
        if 'hearth' not in k or row['freeze']:continue
        jobs.extend((k,v) for v in dict.fromkeys([row['variant'],'overnight_polish']))
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,jobs))

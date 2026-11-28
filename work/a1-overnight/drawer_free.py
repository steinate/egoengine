"""Let the exposed front surface of a passive drawer respond to actual native finger-pad motion."""
from qualification import *
from material_grasp import material
from scipy.interpolate import RegularGridInterpolator
from functools import lru_cache
@lru_cache(10)
def rig(k):
    row=specs[k];e=row['windows'][0];z=dict(np.load(specs[k]['input']['worker']));geo=Geometry(run,dict(row['input'],key=k));tar=target_for(geo,e,z);T=material(geo,e,z);a=e['start'];b=e['end_exclusive']
    delta=T[b-1,:3,3]-T[a,:3,3];axis=unit(delta);up=unit(np.array([0.,0.,1.])-axis*axis[2]);lat=unit(np.cross(up,axis));Q=np.stack((lat,up,axis),axis=1)
    truth=(T[:,:3,3]-T[0,:3,3])@axis;drift=np.linalg.norm((T[:,:3,3]-T[0,:3,3])-truth[:,None]*axis,axis=1).max();assert drift<.004 and np.linalg.norm(delta)>.005
    g=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[e['side'][0].upper()];P=sk.points(g[a])[np.concatenate(sk.tip)]*.001;ctr=P.mean(0)@Q;xx=np.linspace(ctr[0]-.58,ctr[0]+.58,440);yy=np.linspace(ctr[1]-.50,ctr[1]+.50,390);aa,bb=np.meshgrid(xx,yy,indexing='ij');lab=np.column_stack((aa.ravel(),bb.ravel(),np.full(aa.size,ctr[2]-.95)));world=lab@Q.T;sc,M=tar(0);direct=axis@M[:3,:3].T;rays=np.c_[world@M[:3,:3].T+M[:3,3],np.broadcast_to(direct,world.shape)]
    ans=sc.cast_rays(tensor(rays),nthreads=2);dist=ans['t_hit'].numpy();norm=ans['primitive_normals'].numpy()@M[:3,:3];skip=(~np.isfinite(dist))|(abs(norm@axis)<.71);h=lab[:,2]+dist;h[skip]=np.nan
    field=RegularGridInterpolator((xx,yy),h.reshape(aa.shape),bounds_error=False,fill_value=np.nan);return e,Q,field,truth,drift
def pressure(p,field,truth,a,b,mu,with_hand):
    # Compressible finger pads; forces only from the person behind the exposed panel.
    h=field(p[...,:2]);base=p[...,2]-h
    witnessed=np.isfinite(base)&(base-truth[:,None,None]>-.003)&(base-truth[:,None,None]<.0025)
    count=(witnessed.sum(2)>=3).sum(1)
    dt=1/30/16;v=0.;x=0.;history=[0.];peak=0.;contacts=[]
    for f in range(1,len(p)):
        hit=False
        for n in range(1,17):
            val=base[f-1]+(base[f]-base[f-1])*n/16-x
            good=(val>=-.0012)&(val<.009);forces=3.0*np.minimum(1,np.where(good,val+.0012,0.).sum(1)*95)
            force=forces.sum() if with_hand else 0.;peak=max(peak,force);hit|=force>.05
            v+=(force-5.5*v)*dt/.6;v=max(0.,v-mu*dt/.6);x+=v*dt
        history.append(x);contacts.append(hit)
    err=(np.asarray(history)-truth)*1000;moving=abs(np.diff(truth))>.00015
    coverage=np.mean(np.array(contacts)[moving]) if moving.any() else 0.
    return dict(final_mm=round(x*1000,2),reference_mm=round(truth[-1]*1000,2),rmse_mm=round(float(np.sqrt(np.mean(err**2))),2),precontact_excursion_mm=round(float(np.max(np.abs(err[:a+1]))),2),contact_fraction=round(float(coverage),3),frames_two_front_pads=int((count[a:b]>=2).sum()),window_frames=b-a,peak_applied_N=round(peak,2),passed=bool(coverage>=.88 and abs(err[-1])<10 and np.sqrt(np.mean(err**2))<8 and abs(err[:a+1]).max()<4))
def measure(k,v):
    e,Q,field,truth,drift=rig(k);src=worker_path(k,v);z=np.load(src);G=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[e['side'][0].upper()];ids=[pad[np.linspace(0,len(pad)-1,48,dtype=int)] for pad in sk.tip];pt=np.stack([sk.points(g)[ids]*.001@Q for g in G]);a=e['start'];b=e['end_exclusive']
    trials={f'{m}-{int(hand)}':pressure(pt,field,truth,a,b,m,hand) for m,hand in ((.9,True),(.5,True),(.9,False))};out=HERE/'drawer_free'/v;out.mkdir(exist_ok=True,parents=True);(out/(k+'.json')).write_text(json.dumps(dict(key=k,variant=v,worker=sha(src),off_axis_max_mm=round(1000*drift,2),trials=trials,model='playback-free one-axis drawer, 0.6 kg, kinetic brake 0.5 or 0.9 N, damping 5.5 Ns/m; front surface sampled by actual CAD rays, native distal patches up to 3 N each, no latch or hard end stop')))
    print(k,v,trials['0.9-1'],flush=True)
def task(k):
    vs=[plan[k]['variant'],'overnight_drawer_press','overnight_door_escape','overnight_front_face','overnight_free_reach','overnight_compliant_carry','overnight_bounded_body']
    for v in dict.fromkeys(vs):
        if worker_path(k,v).exists():
            try:measure(k,v)
            except Exception:(HERE/(k+'-'+v+'.drawerfree-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(task,[k for k in plan if k.startswith('push_the_storagefurniture') and plan[k]['variant']!='registered_drawer']))

"""Release a registered waste-bin lid under gravity and let measured finger pads lift it from its lower stop."""
from door_pressure import *
from pxr import UsdPhysics
from hashlib import sha256
def check(k,v):
    e,truth,S,c,Q,fields,w,err=geometry(k);src=worker_path(k,v);meta=read(Path(specs[k]['input']['original'])/'scene-check.json')['joint_fit']
    cache=np.load(meta['cache']);asset=Usd.Stage.Open(str(cache['asset']));masses=[]
    for p in asset.Traverse():
        m=p.GetAttribute('physics:mass')
        if m and m.HasAuthoredValueOpinion():masses.append((str(p.GetPath()),m.Get()))
    stage=Usd.Stage.Open(specs[k]['input']['stage']);key=next(path for path in read(Path(specs[k]['input']['original'])/'scene-check.json')['object_matrix_max_abs'] if '/contact_link' in path)
    pr=stage.GetPrimAtPath(key);P=triangles(pr).reshape(-1,3);A=np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T
    # Area-weighted sheet density, including the actual shape of the lip, in hinge coordinates.
    vertices=((P@A[:3,:3].T+A[:3,3]-c)@Q).reshape(-1,3,3)
    area=np.linalg.norm(np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0]),axis=1);centroid=np.average(vertices.mean(1),axis=0,weights=area);uv=vertices[:,:,:2];moment=np.average(((uv**2).sum((1,2))+(uv.sum(1)**2).sum(1))/12,weights=area)
    z=np.load(src);gg=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[e['side'][0].upper()];idx=[pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip];P=np.stack([sk.points(G)[idx]*.001 for G in gg]);P=((P@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q
    gravity=np.array([0.,0.,-9.81])@Q;sign=np.sign(truth[-1]);assert sign and abs(Q[2,2])<.5
    def trial(mass,hand):
        rate=angle=0.;contacts=[];angles=[0.];peak=0.;dt=1/360.;I=mass*moment
        for f in range(1,len(P)):
            touch=False
            for h in range(1,13):
                pp=P[f-1]+(P[f]-P[f-1])*h/12;co,si=np.cos(angle),np.sin(angle);xx=pp[:,:,0]*co+pp[:,:,1]*si;yy=-pp[:,:,0]*si+pp[:,:,1]*co;coords=np.stack((xx,pp[:,:,2]),axis=-1)
                lo,hi=[s(coords) for s in fields];d0=yy-lo;d1=hi-yy;side=d0<=d1;dep=np.where(side,d0,d1);force=np.where(np.isfinite(dep)&(dep>-.0012)&(dep<.008),320*(dep+.0012),0.);force*=np.minimum(1.,4./np.maximum(1e-9,force.sum(1)))[:,None]
                torque=float(np.sum(force*xx*np.where(side,1.,-1))) if hand else 0.;peak=max(peak,abs(torque));touch|=abs(torque)>.002
                xc,yc=centroid[:2];gravtorque=mass*((xc*co-yc*si)*gravity[1]-(xc*si+yc*co)*gravity[0])
                rate+=(torque+gravtorque-.026*rate)*dt/I;rate=np.sign(rate)*max(0.,abs(rate)-.012*dt/I);angle+=rate*dt
                if sign*angle<0:angle=0.;rate=0.
            contacts.append(touch);angles.append(angle)
        dif=np.rad2deg(np.asarray(angles)-truth);moving=np.abs(np.diff(truth))>np.deg2rad(.075);cov=np.mean(np.asarray(contacts)[moving]) if moving.any() else 0.;rms=np.sqrt(np.mean(dif**2));delta=abs(dif[-1])
        return dict(mass_kg=mass,with_hand=hand,final_deg=round(float(np.rad2deg(angle)),2),reference_deg=round(float(np.rad2deg(truth[-1])),2),peak_torque_Nm=round(peak,3),contact_fraction=round(float(cov),3),rmse_deg=round(float(rms),2),passed=bool(hand and delta<6 and rms<6 and cov>.85))
    linkmass=[float(m) for p,m in masses if p.split('/')[-1]=='contact_link' and m and .001<m<5];nom=linkmass[0] if len(linkmass)==1 else .15
    ts=[trial(m,h) for m,h in [(nom,True),(.10,True),(.25,True),(nom,False)]]
    d=HERE/'lid_gravity'/v;d.mkdir(exist_ok=True,parents=True);(d/(k+'.json')).write_text(json.dumps(dict(key=k,worker=sha(src),solver_sha=sha(__file__),asset=str(cache['asset']),measured_mass=bool(linkmass),mass_attributes=masses,reference='no actuator, constant gravity, unilateral closed stop, 0.012 Nm brake, 0.026 Nms/rad hinge damping',com_hinge_m=centroid.tolist(),moment_per_kg=moment,tests=ts)))
    print(k,v,linkmass,ts,flush=True)
if __name__=='__main__':
 for v in ('overnight_bounded_body','overnight_visible_elbow'):
    try:check('open_the_trashcan',v)
    except Exception:print(traceback.format_exc(),flush=True)

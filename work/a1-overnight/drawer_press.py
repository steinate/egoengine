"""Give the Worker enough reach for the entire stroke of the registered drawer face."""
from drawer_face import *
from body_path import twist, mesh_model, clearance
from grade import limits
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
V='overnight_drawer_press'

def fit(k):
    parent='overnight_front_face';src=worker_path(k,parent)
    if not src.exists():return
    z=dict(np.load(src));base=z['local'];G=fk(base,prior['parents'],z['world_transform']);cfg=read(src.with_name('config.json'))
    row=specs[k];e=row['windows'][0];s=e['side'][0].upper();w=names.index(s+'_Hand');u=names.index(s+'_Upperarm');el=names.index(s+'_Forearm');sk=skins[s]
    geo=Geometry(run,dict(row['input'],key=k));T=material(geo,e,z);target=target_for(geo,e,z);a,b=e['start'],e['end_exclusive'];m=(a+b)//2;H=T@np.linalg.inv(T[m]);n=len(G)
    W=G[:,w];desired=H@np.asarray(cfg['contact_frame']);push=np.asarray(cfg['face_direction_world'])
    right=unit((G[0,names.index('R_Upperarm'),:3,3]-G[0,names.index('L_Upperarm'),:3,3])*[1,1,0]);ahead=unit(push*[1,1,0])
    ix=int(np.flatnonzero(prior['parents']<0)[0]);scale=z['world_transform'][...,:3,:3];fr=np.arange(n);mix=ease((fr-a+20)/20)*ease((b+14-fr)/15)
    anchor=np.clip(fr,a,b-1);sample=np.unique(np.r_[0,a-1,np.linspace(a,b-1,18).astype(int),n-1]);ref=prior['rest'][[u,el,w],:3,:3].transpose(0,2,1);mats=[mesh_model(s,'hand'),mesh_model(s,'forearm')];best=None
    for distance in np.arange(0,.221,.02):
        for lat in (-.06,0.,.06):
            for h in (0.,-.04):
                delta=distance*ahead+lat*right+[0.,0.,h];xx=base.copy();xx[:,ix,:3,3]+=np.linalg.solve(scale,delta) if scale.ndim==2 else np.linalg.solve(scale,np.broadcast_to(delta,(n,3))[...,None])[...,0]
                gg=fk(xx,prior['parents'],z['world_transform']);ww=gg[:,w].copy()
                diff=desired[anchor,:3,3]-W[anchor,:3,3]
                ww[:,:3,3]=W[:,:3,3]+mix[:,None]*diff+delta*(1-mix[:,None])
                realize(xx,gg,s,ww);gg=fk(xx,prior['parents'],z['world_transform'])
                err=np.linalg.norm(gg[a:b,w,:3,3]-desired[a:b,:3,3],axis=1).max()*1000
                if best and err*err>best[0]:continue
                for sv in (-.55,-.25,0.,.25,.55):
                    loc=twist(xx[sample],gg[sample],s,sv*mix[sample]);g=fk(loc,prior['parents'],z['world_transform'])
                    angles=np.rad2deg(R.from_matrix((ref@loc[:,[u,el,w],:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3)
                    over=np.maximum(0,angles-[limits(names[j])[0] for j in [u,el,w]])
                    dd=clearance(mats,g,s,skip=3).min();loss=err**2+4*over.max()**2+3*max(0,-4-dd)**2+6*distance+3*abs(lat)+4*abs(h)+.15*abs(sv)
                    if best is None or loss<best[0]:best=(loss,twist(xx,gg,s,sv*mix),dict(root_offset_m=delta.tolist(),swivel_rad=sv,peak_reach_error_mm=err,estimated_limit_excess_deg=float(over.max())))
    loss,x,fitinfo=best
    gg=fk(x,prior['parents'],z['world_transform']);face=cfg['contact_frame'];actual=sk.points(gg[m])*.001
    # Unloaded approach stays entirely outside the contact plane. The closing stroke is kept fixed.
    plane=actual[np.concatenate(sk.tip[1:4])]@push;surface=float(plane.max())
    shift=np.zeros(n)
    for f in list(range(max(0,a-43),a))+list(range(b,min(n,b+29))):
        depth=(sk.points(gg[f])*.001)@push - (surface+(H[f,:3,3]@push))
        shift[f]=max(0.,depth.max()+.002)
    bounds=ease((a-fr)/6)+ease((fr-b+1)/6)
    shift=gaussian_filter1d(maximum_filter1d(shift,7),1.5)*bounds
    dest=gg[:,w].copy();dest[:,:3,3]-=push*shift[:,None];realize(x,gg,s,dest)
    fitinfo['unloaded_withdrawal_m']=shift.round(8).tolist()
    out=folder/V/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(parent=parent,source_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),contact_frame=cfg['contact_frame'],fit=fitinfo)))
    evaluate(k,V);assess((V,k));audit(k,V);print(k,fitinfo,summarize(k,V)['geometry_reasons'],flush=True)
def safe_press(k):
    try:fit(k)
    except Exception:(HERE/(k+'.press-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:list(p.map(safe_press,[k for k in plan if k.startswith('push_the_storagefurniture')]))

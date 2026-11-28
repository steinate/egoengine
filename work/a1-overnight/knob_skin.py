"""Area-weighted finger-pad compliance; angle is driven only by physical hand/knob contact."""
from knob_dynamics import *
from scipy.spatial import cKDTree

def pad_points(k,z,G,M,count=24):
    e=specs[k]['windows'][0];s=e['side'][0].upper();sk=skins[s];ref=sk.points(G[(e['start']+e['end_exclusive'])//2])*.001
    tri=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];areas=np.zeros(len(ref));pt=ref[tri];A=np.linalg.norm(np.cross(pt[:,1]-pt[:,0],pt[:,2]-pt[:,0]),axis=1)/6
    for j in range(3):np.add.at(areas,tri[:,j],A)
    picks=[];weights=[];ranges=[]
    for ii in sk.tip:
        keep=ii[areas[ii]>0];cloud=ref[keep];idx=[int(np.linalg.norm(cloud-cloud.mean(0),axis=1).argmin())]
        if count>=len(keep):idx=list(range(len(keep)))
        else:
            while len(idx)<count:
                dist=np.linalg.norm(cloud[:,None]-cloud[idx],axis=2).min(1);j=int(dist.argmax())
                if dist[j]<1.e-7:break
                idx.append(j)
        nodes=keep[idx];nn=cKDTree(ref[nodes]).query(cloud)[1];ww=np.bincount(nn,weights=areas[keep],minlength=len(nodes))
        valid=ww>0;nodes=nodes[valid];ww=ww[valid];start=len(picks);picks.extend(nodes);weights.extend(ww);ranges.append(slice(start,len(picks)))
    p=np.array([sk.points(g)[picks]*.001 for g in G])
    return p@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3],np.asarray(weights),ranges

def measure(k,v,model=None,full=True):
    src=worker_path(k,v);sig=sha(src);d=HERE/'knob_skin'/v;d.mkdir(exist_ok=True,parents=True);out=d/(k+'.json')
    if out.exists():
        cached=read(out)
        if cached.get('worker')==sig and cached.get('solver_sha256')==sha(__file__) and (not full or '1000-0.65-hand1' in cached['trials']):return cached
    model=model or rig(k);e,truth,axis,c,radius,fiterr,M,field=model;z=np.load(src);G=fk(z['local'],prior['parents'],z['world_transform'])
    result={}
    for count in (24,1000):
        points,area,sl=pad_points(k,z,G,M,count)
        for mu,h in ((.65,True),(.45,True),(.65,False)):
            act,hits,force=run_trial(points,axis,c,radius,field,mu,h,area=area,slices=sl)
            err=np.rad2deg(act-truth);moving=abs(np.diff(truth))>np.deg2rad(.12);contact=float(hits[moving].mean()) if moving.any() else 0.
            pre=float(np.max(np.abs(err[:e['start']+1])))
            result[f'{count}-{mu}-hand{int(h)}']=dict(precontact_peak_deg=round(pre,2),final_deg=round(float(np.rad2deg(act[-1])),2),rmse_deg=round(float(np.sqrt(np.mean(err**2))),2),peak_normal_N=round(force,2),moving_contact_fraction=round(contact,3),passed=bool(abs(err[-1])<8 and np.sqrt(np.mean(err**2))<8 and contact>.9 and pre<3.0))
        if count==24 and not result['24-0.65-hand1']['passed'] and not full:break
    q=dict(key=k,variant=v,worker=sig,reference_deg=round(float(np.rad2deg(truth[-1])),2),hinge_fit_max_mm=round(fiterr*1000,2),radius_mm=round(radius*1000,2),mass_assumed_kg=.055,brake_Nm=.006,pad_layer_m=.0012,normal_stiffness_per_area=4e7,max_digit_N=4.,solver_sha256=sha(__file__),contact_model_sha256=sha(HERE/'knob_dynamics.py'),trials=result);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(q));tmp.replace(out)
    return q
def task(k):
    if not specs[k]['windows'][0].get('object'):return
    model=rig(k)
    for v in [plan[k]['variant'],'overnight_polish','overnight_joint','overnight_supported']:
        if not worker_path(k,v).exists():continue
        r=measure(k,v,model,full=v in (plan[k]['variant'],'overnight_polish'))
        print(k,v,r['reference_deg'],r['trials'].get('1000-0.65-hand1',r['trials']['24-0.65-hand1']),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(task,[k for k in plan if 'hearth' in k]))

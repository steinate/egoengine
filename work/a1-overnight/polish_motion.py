"""Choose the largest smooth wrist displacement that maintains the actual hand contact at every loaded frame."""
from qualification import *
from lock import *
from patchaudit import patches,assess
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor
import os
V=os.environ.get('A1_POLISH_VARIANT','overnight_polish')
def score(x):
    from parts import audit_part
    k=x['key'];v=x['variant'];audit_part((k,v));pp=HERE/'parts'/v/(k+'.json')
    target=0
    if pp.exists():
        for er in read(pp)['events']:
            if 'error' in er:target+=8
            elif er.get('witness_frames') is not None:target+=40*(1-er['witness_frames']/er['frames'])
    return 7*len(x['geometry_reasons'])+.045*x['miss']+.15*x['order_frames']+target+.09*max(x['world_accel_p99'].values())
def fit_one(k):
    item=plan[k]
    if item['freeze'] or item['variant'] in ('registered_drawer','outward_push','knob-brake-184--8.0'):return
    versions=[item['variant']]+[v for v in ('overnight_surface','overnight_material','overnight_contact','overnight_affordance') if (HERE/'checks'/v/(k+'.json')).exists()]
    if V=='overnight_handle_polish':
        versions=[v for v in ('overnight_handle_reach','overnight_trim','overnight_patch') if (HERE/'checks'/v/(k+'.json')).exists()]
        if not versions or not (k.startswith(('hang_the_cup','watering_plants')) or k=='organize_the_colorful_cups'):return
    parent=min(versions,key=lambda v:score(summarize(k,v)));src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();n=len(x);row=specs[k]
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True)
    if (d/'config.json').exists():return
    geo=Geometry(run,dict(row['input'],key=k));tree_map={j:target_for(geo,e,z) for j,e in enumerate(row['windows'])}
    corners=tables[k].get('corners');eq=ConvexHull(np.array(corners)[:,:2]).equations if corners else None
    record={}
    for s,sk in skins.items():
        events=[(j,e) for j,e in enumerate(row['windows']) if e['side'][0].upper()==s]
        if not events:continue
        g=fk(x,prior['parents'],z['world_transform']);w=names.index(s+'_Hand');W=g[:,w]
        dest=W.copy();dest[:,:3,3]=gaussian_filter1d(W[:,:3,3],3.,axis=0,mode='nearest')
        # Average the tangent vectors of neighbouring orientations around each original rotation.
        sm=np.zeros((n,3))
        for h in range(-7,8):
            ii=np.clip(np.arange(n)+h,0,n-1);sm+=np.exp(-.5*(h/2.7)**2)*R.from_matrix(W[:,:3,:3].transpose(0,2,1)@W[ii,:3,:3]).as_rotvec()
        sm/=sum(np.exp(-.5*(h/2.7)**2) for h in range(-7,8))
        dpos=dest[:,:3,3]-W[:,:3,3];selected=np.ones(n);activity={}
        for j,e in events:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
            for f in range(a,b):activity.setdefault(f,[]).append((j,response(k,e,parent)))
        for f,wins in activity.items():
            if np.linalg.norm(dpos[f])<.00003 and np.linalg.norm(sm[f])<.0003:continue
            p=sk.points(g[f]);local=(p-W[f,:3,3]*1000)@W[f,:3,:3]
            used=[(*tree_map[j](f),mod) for j,mod in wins]
            for alpha in (1.,.76,.52,.33,.18,.08,0.):
                if not alpha:break
                rot=W[f,:3,:3]@R.from_rotvec(alpha*sm[f]).as_matrix()
                pos=local@rot.T+(W[f,:3,3]+alpha*dpos[f])*1000
                if eq is not None:
                    xyz=pos*.001;dep=np.minimum(-(xyz[:,:2]@eq[:,:2].T+eq[:,2]).max(1),np.median(np.array(corners)[:,2])-xyz[:,2])
                    if dep.max()>.004:continue
                accepted=True
                for tr,M,mod in used:
                    count,pa,_=contact(pos,sk,tr,M,mod)
                    if not (pa if mod=='push' else count or patches(pos,sk,tr,M,mod=='cloth pinch')):accepted=False;break
                    if mod!='cloth pinch':
                        lp=pos*.001@M[:3,:3].T+M[:3,3];sd=tr.compute_signed_distance(tensor(lp),nthreads=1,nsamples=3).numpy()
                        if sd.min()<-.0025:accepted=False;break
                if accepted:break
            selected[f]=alpha
        if activity:
            # Extend conservative weights through discontinuities, with smooth release into free space.
            low=minimum_filter1d(selected,3);weight=np.minimum(selected,gaussian_filter1d(low,1.2))
        else:weight=selected
        dest[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(sm*weight[:,None]).as_matrix();dest[:,:3,3]=W[:,:3,3]+dpos*weight[:,None];realize(x,g,s,dest)
        record[s]=dict(temporal_sigma_frames=3,weights=weight.round(6).tolist())
    cfg=dict(key=k,parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),weights=record,contact_policy=item['events'])
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');(d/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
    evaluate(k,V);assess((V,k));print(k,check(k,V),flush=True)
def safe(k):
    try:fit_one(k)
    except Exception:(HERE/(k+'.polish-error')).write_text(traceback.format_exc());print('failed',k,flush=True)
if __name__=='__main__':
    keys=[k for k,v in plan.items() if not v['freeze']];keys.sort(key=lambda k:not k.startswith(('recovery','sort_the_rubbish','single_pick','stack_the_boxes')))
    with ProcessPoolExecutor(4) as p:list(p.map(safe,keys))

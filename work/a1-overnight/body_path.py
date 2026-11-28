"""Select a continuous elbow swivel around the shoulder–wrist line, preserving loaded wrist transforms."""
from qualification import *
from lock import realize,ease,R
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import load_npz
from concurrent.futures import ProcessPoolExecutor
import os
V=os.environ.get('A1_BODY_VARIANT','overnight_tail')
bf=run/'a1-body-contact';shape=dict(np.load(bf/'shape.npz'));normals=np.stack([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)],1)
spine=names.index('Spine02')

def cloud_metric(P,body_G):
    levels=shape['z'];support=shape['support']
    y=(P-body_G[:3,3])@body_G[:3,:3]@shape['chest'].T
    n=np.clip((y[:,2]-levels[0])/(levels[1]-levels[0]),0,len(levels)-1.00001)
    l=n.astype(int);u=n-l;hyp=support[l]*(1-u[:,None])+support[l+1]*u[:,None]
    mm=1000*np.maximum.reduce(((y[:,:2]@normals.T-hyp).max(1),y[:,2]-levels[-1],levels[0]-y[:,2]))
    return mm.min()

def mesh_model(s,part):return load_npz(bf/(s+part+'.npz'))

def clearance(mats,g,s,skip=1):
    out=[]
    for m in mats:
        mat=m[::skip];out.append(np.array([cloud_metric(mat@G[:,:3,:].transpose(0,2,1).reshape(-1,3),G[spine]) for G in g]))
    return np.stack(out)

def twist(x,g,s,amount):
    xx=x.copy();ui,ei,wi=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand')];u,e,w=[g[:,j] for j in (ui,ei,wi)]
    axis=unit(w[:,:3,3]-u[:,:3,3]);Q=R.from_rotvec(axis*amount[:,None]).as_matrix()
    newupper=Q@u[:,:3,:3];newfore=Q@e[:,:3,:3]
    xx[:,ui,:3,:3]=g[:,prior['parents'][ui],:3,:3].transpose(0,2,1)@newupper
    xx[:,wi,:3,:3]=newfore.transpose(0,2,1)@w[:,:3,:3]
    return xx

def solve(k,source_variant=None):
    p=plan[k]
    if p['freeze'] or p['variant'] in ('registered_drawer','outward_push','knob-brake-184--8.0'):return
    vv=[p['variant']]+[v for v in ('overnight_contact','overnight_surface','overnight_material','overnight_polish') if (HERE/'checks'/v/(k+'.json')).exists()]
    def penalty(v):
        q=summarize(k,v)
        return 20*len([r for r in q['geometry_reasons'] if r!='手或前臂进入躯干'])+.018*q['miss']+.06*q['order_frames']+.18*max(q['world_accel_p99'].values())+sum(min(6,.055*max(0,-b['min_mm']-8)) for b in q['body'].values())
    base=source_variant or min(vv,key=penalty);audit=summarize(k,base)
    if not any(b['severe'] for b in audit['body'].values()):return
    z=dict(np.load(worker_path(k,base)));x=z['local'].copy();n=len(x);fr=np.arange(n);cfg={}
    for s in 'LR':
        if not any(audit['body'][s+part]['severe'] for part in ('forearm','hand')):continue
        mats=[mesh_model(s,part) for part in ('hand','forearm')]
        evs=[e for e in specs[k]['windows'] if e['side'][0].upper()==s]
        holds=np.zeros(n)
        for e in evs:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));holds=np.maximum(holds,ease((fr-a+18)/18)*ease((b+17-fr)/18))
        g=fk(x,prior['parents'],z['world_transform']);widx=names.index(s+'_Hand');W=g[:,widx]
        before=clearance(mats,g,s,skip=2)
        # Move only the unloaded hand away from the measured jacket. The target remains exactly pinned while loaded.
        hh=before[0];fore=before[1]
        center=g[:,spine,:3,3];hand=W[:,:3,3];shoulder=g[:,names.index(s+'_Upperarm'),:3,3]
        u=shoulder-center;u[:,2]=0;u=unit(u);rad=hand-center;rad[:,2]=0;rad=unit(rad+.035*u)
        rad=unit(.48*rad+.52*u)
        scale=maximum_filter1d(np.maximum(np.maximum(0,9-hh),.4*np.maximum(0,-fore)),11)*.001
        off=gaussian_filter1d((rad*np.clip(scale[:,None],0,.14)),3.,axis=0)*(1-holds[:,None])
        dest=W.copy();dest[:,:3,3]+=off;realize(x,g,s,dest);g=fk(x,prior['parents'],z['world_transform'])
        if before.min()>-15:continue
        # Find the elbow plane at sparse knots; a smooth spline bounds swivel changes between knots.
        frames=np.unique(np.r_[np.arange(0,n,3),n-1]);baseX=x[frames];G=g[frames];angles=np.deg2rad(np.arange(-100,101,8));angles=np.sort(np.unique(np.r_[angles,0.]));cost=[];rest=prior['rest'];joints=[names.index(s+'_'+j) for j in ('Upperarm','Hand')]
        for theta in angles:
            xp=twist(baseX,G,s,np.full(len(G),theta));gp=fk(xp,prior['parents'],z['world_transform'])
            deep=clearance(mats[1:],gp,s,skip=2)[0]
            limits=R.from_matrix((rest[joints,:3,:3].transpose(0,2,1)@xp[:,joints,:3,:3]).reshape(-1,3,3)).magnitude().reshape(-1,2)
            threshold=[152.,74.] if V in ('overnight_bounded_body','overnight_hinge_elbow') else [140.,83.]
            angle_cost=(np.maximum(0,np.rad2deg(limits)-threshold)**2).sum(1)
            cost.append(.48*np.maximum(0,4-deep)**2+.015*np.rad2deg(theta)**2+(300. if V in ('overnight_bounded_body','overnight_hinge_elbow') else 2.)*angle_cost)
        E=np.stack(cost,1);prev=E[0];paths=[]
        trans=.85*(np.rad2deg(angles[:,None]-angles[None,:]))**2
        for ee in E[1:]:
            val=prev[:,None]+trans;ix=val.argmin(0);prev=val[ix,np.arange(len(angles))]+ee;paths.append(ix)
        path=[int(prev.argmin())]
        for ix in paths[::-1]:path.append(int(ix[path[-1]]))
        rot=gaussian_filter1d(np.interp(fr,frames,angles[path[::-1]]),2.2);x=twist(x,g,s,rot)
        cfg[s]=dict(swivel_radians=rot.round(8).tolist(),unloaded_wrist_offset_m=off.round(7).tolist())
    d=folder/V/k;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,parent=base,parent_sha256=sha(worker_path(k,base)),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),sides=cfg)))
    evaluate(k,V);assess((V,k));print(k,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.body-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze'] and (HERE/'scores'/r['variant']/(k+'.json')).exists() and any(b['severe'] for b in summarize(k,r['variant'])['body'].values())]
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))

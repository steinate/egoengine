"""Find the smallest continuous forearm twist and residual wrist correction at sub-degree boundary violations."""
from arm_branch import *
V='overnight_trim'
def trim(k, base=None, version=V):
    variants=['overnight_pronation','overnight_arm_branch','overnight_bounded_body','overnight_patch','overnight_tail','overnight_contact','overnight_surface','overnight_material']
    usable=[]
    for v in variants:
        f=HERE/'scores'/v/(k+'.json')
        if not f.exists():continue
        q=read(f);r=q['geometry_reasons']
        if r and set(r)<=set(['关节总角超限']) and q['gate']['joints']['peak']<=9:usable.append((q['gate']['joints']['peak'],v))
    if base is None:
        if not usable:return
        base=min(usable)[1]
    z=dict(np.load(worker_path(k,base)));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);hist={}
    for s in 'LR':
        u,e,w=[names.index(s+'_'+t) for t in ('Upperarm','Forearm','Hand')]
        axis=unit(g[:,w,:3,3]-g[:,e,:3,3]);F=g[:,e,:3,:3];W=g[:,w,:3,:3]
        angles0=np.radians(np.linspace(-15,15,61));cost=[]
        for a in angles0:
            frame=R.from_rotvec(axis*a).as_matrix()@F
            joints=np.stack([g[:,u,:3,:3].transpose(0,2,1)@frame,frame.transpose(0,2,1)@W],1)
            measure=angles(prior['rest'][[e,w],:3,:3].transpose(0,2,1)@joints)
            cost.append(600*np.square(np.maximum(0,measure-[164.5,76.5])).sum(1)+.3*np.rad2deg(a)**2)
        E=np.stack(cost,1);prev=E[0];ptr=[];pen=.7*np.rad2deg(angles0[:,None]-angles0[None])**2
        for row in E[1:]:
            v=prev[:,None]+pen;ix=v.argmin(0);prev=v[ix,np.arange(len(ix))]+row;ptr.append(ix)
        path=[int(prev.argmin())]
        for step in ptr[::-1]:path.append(int(step[path[-1]]))
        a=angles0[path[::-1]];frame=R.from_rotvec(axis*a[:,None]).as_matrix()@F
        x[:,e,:3,:3]=g[:,u,:3,:3].transpose(0,2,1)@frame
        x[:,w,:3,:3]=frame.transpose(0,2,1)@W;hist[s]=dict(twist_deg=np.rad2deg(a).round(2).tolist())
        # Residual bounds can involve a finger rather than the wrist; only project the angular excess.
        jj=[t for t,name in enumerate(names) if name.startswith(s+'_') and (name[2:] in ('Clavicle','Upperarm','Forearm','Hand') or name[2:-1] in DIGITS)]
        rest=prior['rest'][jj,:3,:3];rv=R.from_matrix((rest.transpose(0,2,1)@x[:,jj,:3,:3]).reshape(-1,3,3)).as_rotvec().reshape(len(x),len(jj),3)
        lim=np.deg2rad([limits(names[t])[0] for t in jj]);norm=np.linalg.norm(rv,axis=2);gain=np.minimum(1,lim/np.maximum(norm,1e-9));x[:,jj,:3,:3]=rest@R.from_rotvec((rv*gain[:,:,None]).reshape(-1,3)).as_matrix().reshape(len(x),-1,3,3)
    cfg=read(worker_path(k,base).with_name('config.json'));extra={name:cfg[name] for name in ('scene_override','root_offset_m') if name in cfg}
    dst=folder/version/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=x));(dst/'config.json').write_text(json.dumps(dict(**extra,parent=base,source_sha256=sha(worker_path(k,base)),worker_sha256=sha(dst/'worker.npz'),solver_sha256=sha(__file__),wrist=hist)))
    evaluate(k,version);assess((version,k));print(k,summarize(k,version)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k,r in plan.items():
        if r['freeze']:continue
        try:trim(k)
        except Exception:traceback.print_exc()

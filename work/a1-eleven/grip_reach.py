"""Select a fixed, upright stance that reaches the material-locked wrist without straight-elbow singularities."""
from fit_surface import *
from grade import limits
for k in jobs:
    row=next(r for r in rows if r['key']==k);v=row['recorded_view'];m=row['config']['views'][v]['input'];parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].copy()
    raw=np.load(root.parent/Path(cfg['refit']['parent_worker']).parents[2].name/'smooth'/k/'worker.npz')
    ref=raw['local'];g=fk(ref,prior['parents'],z['world_transform']);s=cfg['interaction_windows'][0]['side'][0].upper()
    sh,el,wr=[names.index(s+'_'+t) for t in ('Upperarm','Forearm','Hand')]
    rest=prior['rest'][[sh,el,wr],:3,:3];lim=np.array([limits(names[j])[0] for j in (sh,el,wr)]);cc=np.load(src.with_name('corrections.npz'));goal=g[:,wr,:3,3]+cc['world_delta_m'];orient=cc['world_rotation'];ro=np.flatnonzero(prior['parents']<0)[0]
    joint=np.array([sh,el,wr]);K=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');eyes=K['T_world_from_camera_cv'][:,:3,3];cam_z=K['T_world_from_camera_cv'][:,:3,2];lens=np.linalg.norm(g[:,el,:3,3]-g[:,sh,:3,3],axis=1)+np.linalg.norm(g[:,wr,:3,3]-g[:,el,:3,3],axis=1)
    def movement(d,ids):
        xx=x[ids].copy();xx[:,ro,:3,3]+=np.linalg.solve(z['world_transform'][:3,:3],d);gg=g[ids].copy();gg[:,:,:3,3]+=d
        reach(xx,gg,s,goal[ids]-gg[:,wr,:3,3],orient[ids]);return xx
    ids=np.unique(np.r_[np.arange(0,len(x),5),np.arange(len(x)-32,len(x))]);best=None
    for dx in np.arange(-.08,.19,.03):
      for dy in np.arange(-.035,.20,.03):
       for dz in [-.09,-.055,-.025,0,.035,.07]:
        d=np.array([dx,dy,dz]);excess=(np.linalg.norm(goal[ids]-g[ids,sh,:3,3]-d,axis=1)-lens[ids]+.024).clip(0)*1000
        xx=movement(d,ids);A=xx[:,joint,:3,:3];angle=np.rad2deg(np.arccos(((np.trace(rest.transpose(0,2,1)@A,axis1=2,axis2=3)-1)/2).clip(-1,1)))
        vel=np.rad2deg(np.arccos(((np.trace(A[:-1].transpose(0,1,3,2)@A[1:],axis1=2,axis2=3)-1)/2).clip(-1,1)))/np.diff(ids)[:,None]
        shoulder=g[ids,sh,:3,3]+d-eyes[ids];depth=(shoulder*cam_z[ids]).sum(1);lateral=np.linalg.norm(shoulder-cam_z[ids]*depth[:,None],axis=1)
        score=2*excess.max()**2+5*(angle-lim+2).clip(0).max()**2+12*(vel.max()-1.8)**2+np.mean(vel**2)+700*np.linalg.norm(d)**2+20000*np.max(np.where((depth>-.02)&(depth<.24),(.13-lateral).clip(0),0))**2
        if best is None or score<best[0]:best=score,d
    d=best[1];x=movement(d,np.arange(len(x)))
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[dict(fixed_stance_m=d.tolist(),cost=float(best[0]),objective='elbow extension margin, joint-limit envelope and per-frame joint speed at the material-locked wrist')],dict(stance_m=d,wrist_goal=goal))

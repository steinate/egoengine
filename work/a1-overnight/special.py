"""Preserve the registered drawer stage and the no-handle door's outward-push contact."""
from body_path import *
from grade import joint_limits
from lock import R
from functools import partial
import importlib.util
def source_module(module,path):
    sp=importlib.util.spec_from_file_location(module,path);mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);return mod

def joint_path(k,d,back=0.,lateral=0.,gain=1.):
    src=worker_path(k,plan[k]['variant']);z=dict(np.load(src));x=z['local'].copy();gs=fk(x,prior['parents'],z['world_transform']);side='L' if k.startswith('push') else 'R';mats=[mesh_model(side,'hand'),mesh_model(side,'forearm')];n=len(x);fr=np.arange(n)
    w=names.index(side+'_Hand')
    if back or lateral:
        # Horizontal, episode-constant stance adjustment. All camera matrices remain from the dataset.
        right=gs[0,names.index('R_Upperarm'),:3,3]-gs[0,names.index('L_Upperarm'),:3,3];right[2]=0;right=unit(right)
        direction=np.cross(right,np.array([0.,0.,1.]));centroid=gs[:,w,:3,3].mean(0)-gs[:,spine,:3,3].mean(0)
        direction*=np.sign(direction@centroid) or 1
        shift=-back*direction+lateral*right;rootidx=int(np.flatnonzero(prior['parents']<0)[0]);wt=np.asarray(z['world_transform'])
        transform=wt[..., :3,:3];delta=np.linalg.solve(transform,shift) if transform.ndim==2 else np.einsum('fji,j->fi',transform,shift)
        x[:,rootidx,:3,3]+=delta
        originally=gs[:,w].copy();gs=fk(x,prior['parents'],z['world_transform']);realize(x,gs,side,originally);gs=fk(x,prior['parents'],z['world_transform'])
    a=58 if side=='L' else 88
    if side=='L':
        dist=clearance(mats,gs,side)[0];c=gs[:,spine,:3,3];hand=gs[:,w,:3,3];u=gs[:,names.index(side+'_Upperarm'),:3,3]-c;u[:,2]=0;u=unit(u);v=hand-c;v[:,2]=0;rad=unit(.7*u+.3*unit(v))
        ww=ease((a-fr)/18);off=gaussian_filter1d(rad*maximum_filter1d(np.maximum(0,(12.-dist)*.001*gain),9)[:,None],2.4,axis=0)*ww[:,None]
        W=gs[:,w].copy();W[:,:3,3]+=off;realize(x,gs,side,W);gs=fk(x,prior['parents'],z['world_transform'])
    ui,ei=[names.index(side+'_'+t) for t in ('Upperarm','Forearm')]
    sample=np.unique(np.r_[np.arange(0,n,2),n-1]);cen=gs[sample];costs=[];states=np.deg2rad(np.arange(-110,111,5));rest=prior['rest'][[ui,ei,w],:3,:3].transpose(0,2,1)
    for theta in states:
        xx=twist(x[sample],cen,side,np.full(len(cen),theta));gg=fk(xx,prior['parents'],z['world_transform'])
        dd=clearance(mats[1:],gg,side,skip=2)[0];angles=np.rad2deg(R.from_matrix((rest@xx[:,[ui,ei,w],:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3)
        costs.append(np.maximum(0,2-dd)**2+12*np.maximum(0,angles-[154,164,76.5]).sum(1)**2+.003*np.rad2deg(theta)**2)
    C=np.stack(costs,1);pen=.28*np.rad2deg(states[:,None]-states[None,:])**2;last=C[0];prev=[]
    for e0 in C[1:]:
        val=last[:,None]+pen;ix=val.argmin(0);last=val[ix,np.arange(len(ix))]+e0;prev.append(ix)
    path=[last.argmin()]
    for pt in prev[::-1]:path.append(pt[path[-1]])
    swivel=gaussian_filter1d(np.interp(fr,sample,states[path[::-1]]),1.4);x=twist(x,gs,side,swivel)
    dest=d/'worker.npz';np.savez_compressed(dest,**dict(z,local=x))
    gg=fk(x,prior['parents'],z['world_transform']);body={s:clearance([mesh_model(s,'hand'),mesh_model(s,'forearm')],gg,s).min(1).tolist() for s in 'LR'}
    return dict(parent=plan[k]['variant'],worker_sha256=sha(dest),source_sha256=sha(src),elbow_swivel_rad=swivel.tolist(),joint_limits=joint_limits(dest),body_minimum_mm=body)

def task(k,back=0.,lateral=0.,gain=1.,dest=None):
    d=dest or folder/'overnight_registered'/k;d.mkdir(parents=True,exist_ok=True);cfg=joint_path(k,d,back,lateral,gain);cfg.update(stance_back_m=back,stance_lateral_m=lateral,standby_gain=gain)
    if k.startswith('push_'):
        sys.path.insert(0,str(run/'a1-drawer-register'))
        mod=source_module('registered_drawer_check',run/'a1-drawer-register/check.py');_,proof=mod.audit(d)
        stage=read(run/'a1-drawer-register/config.json')['stage_sha256'];cfg.update(registered_stage_sha256=stage,interaction='front drawer face',geometry=proof)
        valid=proof['two_pads']==proof['contact_frames']==proof['visible'] and max(proof[v] for v in ('door_depth','cabinet_depth','table_depth'))<2 and proof['cross']==0
    else:
        from door_outward import door,shell,T,skin,to_shell,signed,transform
        gg=fk((z:=np.load(d/'worker.npz'))['local'],prior['parents'],z['world_transform']);deep=[];contacts=[];cs=[];ed0=np.load(run/'a1-slender-grip/skin-R.npz')['tri'];edges=np.unique(np.sort(ed0[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        for f,g in enumerate(gg):
            p=skin.points(g)*.001;y=transform(np.linalg.inv(T[f]),p);sh=transform(to_shell[f],p);tests=[]
            for sc,pts in ((door,y),(shell,sh)):
                tests.append(float(max(0,-signed(sc,pts).min()*1000)) if raycross(sc,pts,edges)>=3 else 0.)
            deep.append(tests);n=0
            for ix in skin.tip[1:4]:
                v=y[ix];near=door.compute_closest_points(tensor(v),nthreads=1);pt=near['points'].numpy();nr=near['primitive_normals'].numpy();D=v-pt;side=nr[:,1]*np.where((D*nr).sum(1)>=0,1,-1)
                ok=(side<-.65)&(D[:,1]<.0002)&(np.linalg.norm(D,axis=1)<.0035);n+=int(ok.sum()>=3 and np.ptp(pt[ok],axis=0).max()>.0015)
            cs.append(bool(crossings(p*1000,skin,g,'R')));contacts.append(n)
        valid=not any(cs) and min(contacts[88:])>=2 and np.max(deep)<4
        cfg.update(interaction='outward pressure on inner door surface',geometry=dict(door_shell_peak_mm=np.max(deep,axis=0).tolist(),two_inside_pads=sum(i>=2 for i in contacts[88:]),expected=len(contacts)-88,cross=sum(cs)))
    valid=valid and not cfg['joint_limits']['frames'] and min(sum(cfg['body_minimum_mm'].values(),[]))>=-22
    cfg.update(key=k,validated=bool(valid),solver_sha256=sha(__file__));(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['validated'],cfg['body_minimum_mm'],cfg['geometry'],flush=True)
if __name__=='__main__':
    for k in ['push_the_storagefurniture_left_arm_middle','open_the_microwave_right_arm_part2']:
        try:task(k)
        except Exception:traceback.print_exc()

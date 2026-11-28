"""Choose a visible part of a recorded moving surface, penalizing hand/scene penetration and unsupported grips."""
from fit_surface import *
from scipy.optimize import least_squares
def fix(k):
 r=next(a for a in rows if a['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];d=run/read(root/'keys.json')[k];src=d/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);cfg=read(src.with_name('config.json'));cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');K=cam['K_fx_fy_cx_cy'];C=cam['T_camera_cv_from_world'];geom=Geometry(run,dict(m,key=k));evs=read(d/'result'/(k+'.json'))['events'];tt=np.arange(len(x));rec=[];saves={}
 for j,(ev,e) in enumerate(zip(evs,cfg['interaction_windows'])):
    if not ev['out']:continue
    s=ev['side'];wr=names.index(s+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);ids,pads=sample_skin(sk);sc,it=surface(geom,e)
    if sc is None:continue
    T=np.linalg.inv(it);a=min(lo for lo,hi in ev['out']);b=max(hi for lo,hi in ev['out']);fr=np.unique(np.r_[np.linspace(a,b,7).astype(int),[(lo+hi)//2 for lo,hi in ev['out']],max(0,a-12),min(len(x)-1,b+12)])
    P=np.asarray([sk.points(g[f])[ids]*.001 for f in fr]);local=P@it[fr,:3,:3].transpose(0,2,1)+it[fr,None,:3,3];ref=local[len(fr)//2];ds=sc.compute_distance(tensor(ref),nthreads=1).numpy();anchor=ref[np.argsort(ds)[:8]].mean(0)
    w=np.clip((tt-a+32)/29,0,1)*np.clip((b+32-tt)/29,0,1);w=w*w*(3-2*w);anchors=np.einsum('fij,j->fi',T[:,:3,:3],anchor)+T[:,:3,3]
    def moved(q,fr):
        Q=Rotation.from_rotvec(w[fr,None]*q[3:]/100).as_matrix();D=T[fr,:3,:3]@Q@T[fr,:3,:3].transpose(0,2,1);shift=(T[fr,:3,:3]@q[:3])*w[fr,None]/1000;return D,shift
    def loss(q):
        D,shift=moved(q,fr);world=(P-anchors[fr,None])@D.transpose(0,2,1)+anchors[fr,None]+shift[:,None];loc=world@it[fr,:3,:3].transpose(0,2,1)+it[fr,None,:3,3];ds=sc.compute_signed_distance(tensor(loc),nthreads=1,nsamples=3).numpy()*1000
        tips=np.stack([abs(ds[:,t]).min(1) for t in pads],1);cent=np.stack([world[:,t].mean(1) for t in pads],1);cv=cent@C[fr,:3,:3].transpose(0,2,1)+C[fr,None,:3,3];uv=cv[:,:,:2]/cv[:,:,2:]*K[fr,None,:2]+K[fr,None,2:];out=np.maximum(np.maximum(7-uv,uv-np.array([633,353])),0).max(2);inside=np.sort(out,axis=1)[:,:2]
        return np.r_[np.minimum(np.sort(ds,axis=1)[:,:8]-.6,0).flatten()*1.5,(np.sort(tips,axis=1)[:,:2]-2.8).clip(0).flatten()*2,inside.flatten()*.7,q*.05]
    def J(q):
        base=loss(q);h=.2;return np.column_stack([(loss(q+u*h)-base)/h for u in np.eye(6)])
    guesses=[np.zeros(6),np.array([0,8,-7,10,0,-5])]
    best=min((least_squares(loss,a0,jac=J,bounds=([-75]*3+[-80]*3,[75]*3+[80]*3),max_nfev=40,ftol=.001) for a0 in guesses),key=lambda sol:sol.cost);q=best.x;D,shift=moved(q,tt);wp=g[:,wr,:3,3];delta=np.einsum('fij,fj->fi',D,wp-anchors)+anchors+shift-wp;reach(x,g,s,delta,D@g[:,wr,:3,:3]);g=fk(x,prior['parents'],z['world_transform']);rec.append(dict(window=[a,b],object=ev['obj'],affordance_parameters=q.tolist()));saves[str(j)]=q
 write_task(r,src,cfg,z,x,np.load(m['worker'])['local'],rec,saves)
for k in jobs:fix(k)

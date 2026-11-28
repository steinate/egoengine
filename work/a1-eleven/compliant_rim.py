"""Lock the native pad contact to the same material patch during the rotation or lift."""
from solver import schedule
from fit_surface import *
def rotblend(B,A,w):
 return B@Rotation.from_rotvec(Rotation.from_matrix(B.transpose(0,2,1)@A).as_rotvec()*w[:,None]).as_matrix()
def fit(k):
 r=next(r for r in rows if r['key']==k);v=r['recorded_view'];m=r['config']['views'][v]['input'];p=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(p));cfg=read(p.with_name('config.json'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(g);geo=Geometry(run,dict(m,key=k));opt=read(root/'options.json')
 e=cfg['interaction_windows'][opt.get('event',0)];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();sc,inv=surface(geo,e);T=np.linalg.inv(inv);f=opt['frame'];w=schedule(n,a,b);w=(w**2)*(3-2*w)
 lo,hi=opt['transition'];u=np.clip((np.arange(n)-lo)/(hi-lo),0,1);w*=1-u**3*(10-15*u+6*u**2)
 wr=names.index(s+'_Hand');W=inv[f]@g[f,wr];idx=np.arange(n).clip(a,b-1);goal=T[idx]@W;change=(goal[:,:3,3]-g[:,wr,:3,3])*w[:,None];O=rotblend(g[:,wr,:3,:3],goal[:,:3,:3],w)
 for d in ('Thumb','Index','Mid','Ring','Pinky'):
    for i in (1,2,3):
        j=names.index(s+'_'+d+str(i));old=x[:,j,:3,:3];x[:,j,:3,:3]=rotblend(old,np.broadcast_to(old[f],old.shape),w)
 reach(x,g,s,change,O);write_task(r,p,cfg,z,x,np.load(m['worker'])['local'],[dict(function='material_fixed_grip',digit_pose_frame=f,frame_range=[a,b],release_blend=[lo,hi],object_from_wrist=W.tolist())],{'world_delta_m':change,'world_rotation':O})
for k in jobs:fit(k)

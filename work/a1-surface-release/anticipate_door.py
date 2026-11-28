"""Retarget the early part of the original reach in door coordinates, before the first measurable door motion."""
from fit_surface import *
k='open_the_microwave_right_arm_part1';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];src=run/'a1-contact-refit-v22/smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);cfg=read(src.with_name('config.json'));D,inv=surface(Geometry(run,dict(m,key=k)),cfg['interaction_windows'][0]);T=np.linalg.inv(inv);t=np.arange(len(x));s=np.clip((t-30)/95,0,1);advance=48*(1-s*s*(3-2*s));clock=t+advance;L=clock.astype(int).clip(0,len(t)-1);U=(L+1).clip(0,len(t)-1);blend=(clock-L).clip(0,1)
def interpolate(A,B):
 return A@Rotation.from_rotvec(Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()*blend[:,None]).as_matrix()
wr=names.index('R_Hand');W=inv@g[:,wr];Q=interpolate(W[L,:3,:3],W[U,:3,:3]);P=(1-blend[:,None])*W[L,:3,3]+blend[:,None]*W[U,:3,3];delta=(T[:,:3,:3]@P[:,:,None])[...,0]+T[:,:3,3]-g[:,wr,:3,3];y=x.copy()
for j,n in enumerate(names):
 if n.startswith('R_') and n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'):
    a=x[:,j,:3,:3];y[:,j,:3,:3]=interpolate(a[L],a[U])
reach(y,g,'R',delta,T[:,:3,:3]@Q);y[t>=125]=x[t>=125]
write_task(r,src,cfg,z,y,np.load(m['worker'])['local'],[{'source_hand_advance_at_start_frames':48,'rejoins_frame':125,'pose_space':'door local'}],{'hand_sample_time':clock})

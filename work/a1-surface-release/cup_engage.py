"""Bring the same held fingertip posture forward to cover the beginning of the observed lift."""
from fit_surface import *
k='hang_the_cup_on_rack_right_arm';r=next(row for row in rows if row['key']==k);m=r['config']['views']['tasks']['input'];src=run/'a1-contact-refit-v35/smooth'/k/'worker.npz';data=dict(np.load(src));x=data['local'].copy();N=len(x);t=np.arange(N);g=fk(x,prior['parents'],data['world_transform']);cfg=read(src.with_name('config.json'));ev=cfg['interaction_windows'][0]
sc,inv=surface(Geometry(run,dict(m,key=k)),ev);T=np.linalg.inv(inv);j=names.index('R_Hand');skin=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R')
def grade(f):
 P=skin.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];ds=sc.compute_distance(tensor(P),nthreads=1).numpy()*1000;tip=sorted(ds[ix].min() for ix in skin.tip);return max(0,tip[1]-2.5)*5+max(0,ds.min()-1.5)*4+.03*(f-119)
f=min(range(119,144),key=grade);target=T@(inv[f]@g[f,j]);hold=np.clip((t-94)/16,0,1)*np.clip((137-t)/15,0,1);hold=hold**2*(3-2*hold)
def interp(A,B):
 return A@Rotation.from_rotvec(Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()*hold[:,None]).as_matrix()
reach(x,g,'R',(target[:,:3,3]-g[:,j,:3,3])*hold[:,None],interp(g[:,j,:3,:3],target[:,:3,:3]))
for jj,n in enumerate(names):
 if n.startswith('R_') and n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'):
    a=x[:,jj,:3,:3];x[:,jj,:3,:3]=interp(a,np.broadcast_to(a[f],a.shape))
write_task(r,src,cfg,data,x,np.load(m['worker'])['local'],[dict(contact_frame=f,engagement=110,release=137)],{'activation':hold,'grasp_transform':inv[f]@g[f,j]})

"""Close a second native finger before lift, while fixing wrist, palm, and first contact."""
from fit_surface import *
k='hang_the_cup_on_rack_right_arm';r=next(row for row in rows if row['key']==k);m=r['config']['views']['tasks']['input'];src=run/'a1-contact-refit-v35/smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();cfg=read(src.with_name('config.json'));e=cfg['interaction_windows'][0];sc,M=surface(Geometry(run,dict(m,key=k)),e);g=fk(x,prior['parents'],z['world_transform']);sk=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R');t=np.arange(len(x));w=np.clip((t-90)/18,0,1)*np.clip((139-t)/17,0,1);w=w*w*(3-2*w);fr=np.arange(106,127,2);best=None
for j,digit in enumerate(('Thumb','Index','Mid','Ring','Pinky')):
 bones=[names.index('R_'+digit+str(j)) for j in (1,2,3)];axes=np.eye(3)
 def samples(angles):
    y=x[fr].copy()
    for b,ratio in zip(bones,[1.,.7,.4]):y[:,b,:3,:3]=y[:,b,:3,:3]@Rotation.from_rotvec(w[fr,None]*np.array(angles)[None]*ratio).as_matrix()
    G=fk(y,prior['parents'],z['world_transform']);P=np.asarray([sk.points(a)*.001 for a in G]);p=P@M[fr,:3,:3].transpose(0,2,1)+M[fr,None,:3,3];ds=sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()*1000
    gaps=np.sort(np.stack([abs(ds[:,v]).min(1) for v in sk.tip],axis=1),axis=1);return np.r_[4*(gaps[:,1]-5.).clip(0),2*np.minimum(np.sort(ds[:,sk.digit[j]],axis=1)[:,:5]-.1,0).flatten(),np.array(angles)*4]
 from scipy.optimize import least_squares
 def jac(q):v=samples(q);return np.column_stack([(samples(q+u*.008)-v)/.008 for u in axes])
 sol=least_squares(samples,[0.,0.,0.],jac=jac,bounds=(-.32,.32),max_nfev=26)
 if best is None or sol.cost<best[0]:best=(sol.cost,j,sol.x,bones)
cost,j,q,bones=best
for bone,ratio in zip(bones,[1.,.7,.4]):x[:,bone,:3,:3]=x[:,bone,:3,:3]@Rotation.from_rotvec(w[:,None]*q*ratio).as_matrix()
write_task(r,src,cfg,z,x,np.load(m['worker'])['local'],[dict(finger=j,rotation_vector=q.tolist(),interval=[90,139])],{'activation':w})

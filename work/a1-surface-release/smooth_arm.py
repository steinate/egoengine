from fit_surface import *
from scipy.spatial.transform import Rotation as R
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);s=read(root/'smoothing.json');parent=run/s['parent'];p=parent/'smooth'/k/'worker.npz';z=dict(np.load(p));x=z['local'].copy();cfg=read(p.with_name('config.json'));t=np.arange(len(x));js=[names.index('R_'+n) for n in ['Upperarm','Forearm','Hand']];a=x[:,js,:3,:3];q=R.from_matrix(a.reshape(-1,3,3)).as_quat().reshape(len(x),len(js),4);q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1),axis=0)[:,:,None];b=R.from_quat(gaussian_filter1d(q,s['sigma'],axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(a.shape)
if s.get('local_only'):
    # Only damp abrupt pose changes and their immediate neighbourhood.
    v=R.from_matrix((a[1:]@a[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(len(t)-1,len(js),3)*180/np.pi
    risk=np.r_[0,np.linalg.norm(v,axis=-1).max(1)]>5.1
    w=gaussian_filter1d(maximum_filter1d(risk.astype(float),15),2)
else:w=np.ones(len(x))
diff=R.from_matrix((a.transpose(0,1,3,2)@b).reshape(-1,3,3)).as_rotvec().reshape(len(x),len(js),3)
x[:,js,:3,:3]=a@R.from_rotvec((diff*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(a.shape)
write_task(r,p,cfg,z,x,np.load(r['config']['views']['tasks']['input']['worker'])['local'],[s],{'joints':np.array(js),'weight':w})

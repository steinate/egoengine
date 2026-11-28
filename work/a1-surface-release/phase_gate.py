"""Use a visible grip only where the source grip leaves the official head view, then return to the source release."""
from fit_surface import *
k='organize_the_teaboxes_language';r=next(q for q in rows if q['key']==k);m=r['config']['views']['tasks']['input'];a=run/'a1-contact-refit-v22/smooth'/k/'worker.npz';b=run/'a1-contact-refit-v57/smooth'/k/'worker.npz';z=dict(np.load(a));x=z['local'].copy();B=np.load(b)['local'];A=x[:,:,:3,:3];M=B[:,:,:3,:3];t=np.arange(len(x));u,v,y,h=read(root/'blend.json')
w=np.clip((t-u)/(v-u),0,1)*np.clip((h-t)/(h-y),0,1);w=w*w*(3-2*w)
q=Rotation.from_matrix((A.transpose(0,1,3,2)@M).reshape(-1,3,3)).as_rotvec().reshape(len(t),-1,3)
x[:,:,:3,:3]=A@Rotation.from_rotvec((q*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(M.shape)
write_task(r,a,read(a.with_name('config.json')),z,x,np.load(m['worker'])['local'],[dict(visible_grasp=str(b),phase=[u,v,y,h])],{'weights':w})

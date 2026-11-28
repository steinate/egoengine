"""Connect the end of the first left grasp to the tray approach above the table edge."""
from fit_surface import *
from scipy.spatial.transform import Slerp
k='stack_the_boxes_right_left';r=next(r for r in rows if r['key']==k);m=r['config']['views'][r['recorded_view']]['input'];src=run/'a1-contact-refit-v33/smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();t=np.arange(len(x));left0,left1=571,761;ii=np.arange(left0,left1+1)
a=(ii-left0)/(left1-left0);ease=a*a*(3-2*a);w=np.clip((ii-left0)/18,0,1)*np.clip((left1-ii)/18,0,1);w=w*w*(3-2*w)
for name in ['Upperarm','Forearm','Hand']:
 j=names.index('L_'+name);M=x[ii,j,:3,:3];B=Slerp([0,1],Rotation.from_matrix(M[[0,-1]]))(ease).as_matrix();v=Rotation.from_matrix(M.swapaxes(1,2)@B).as_rotvec();x[ii,j,:3,:3]=M@Rotation.from_rotvec(v*w[:,None]).as_matrix()
g=fk(x,prior['parents'],z['world_transform']);sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L');corn=np.asarray(tables[k]['corners']);hull=ConvexHull(corn[:,:2]).equations;top=np.median(corn[:,2]);raw=np.zeros(len(t))
for f in ii:
 p=sk.points(g[f])*.001;inside=(p[:,:2]@hull[:,:2].T+hull[:,2]).max(1)<0
 if inside.any():raw[f]=max(0,top+.001-p[inside,2].min())
off=np.zeros((len(t),3));off[ii,2]=gaussian_filter1d(maximum_filter1d(raw,37),5)[ii]*w
reach(x,g,'L',off,g[:,names.index('L_Hand'),:3,:3])
write_task(r,src,read(src.with_name('config.json')),z,x,np.load(m['worker'])['local'],[{'free_between_contacts':[left0,left1],'table_clearance_m':.001}],{'weight':w,'translation':off})

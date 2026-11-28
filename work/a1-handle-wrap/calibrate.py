from handle import *
import open3d as o
for k in ('pour_water_left_arm','pour_water_right_arm'):
 c=load(k);F=c['F'];T=c['T'][c['b']];tri=np.load(c['d']/'tri.npz')['tri'].reshape(-1,3)@T[:3,:3].T+T[:3,3];obj=o.t.geometry.RaycastingScene();obj.add_triangles(tri.astype('f'),np.arange(len(tri),dtype='uint32').reshape(-1,3))
 for name in ('candidates','broad'):
    a=np.load(here/k/(name+'.npz'))['targets'];flat=a.reshape(-1,3)*.001;res=obj.compute_closest_points(o.core.Tensor(flat.astype('f')));delta=(res['points'].numpy()-flat)*1000;dist=np.linalg.norm(delta,axis=1).reshape(a.shape[:2])
    print(k,name,'nearest CAD gap',np.median(dist,axis=0).round(1),'delta mm',np.median(delta,axis=0).round(1))

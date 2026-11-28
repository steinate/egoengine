from inspect_motion import *
from source_mesh import Geometry as MeshGeometry
from parts import surface_samples,handle_hole
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def target_id(e):
    return e.get('object') or (e.get('link') if e.get('mode')=='food' else None)
def extract(k,j):
    e=specs[k]['windows'][j]
    if e.get('mode')=='food' and e.get('link')=='food':
        stage=Usd.Stage.Open(specs[k]['input']['stage']);root=stage.GetPrimAtPath('/World/Food/Aligned');tri=triangles(root)
        xf=UsdGeom.Xformable(root);T=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(f)).T for f in range(plan[k]['frames'])])
        U,sv,Vt=np.linalg.svd(T[0,:3,:3]);R0=U@Vt
        base=R0.T@T[0,:3,:3];tri=tri@base.T;T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(base);assert np.max(abs(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3]-np.eye(3)))<1.e-4
        return tri,T
    geo=MeshGeometry(run,dict(specs[k]['input'],key=k),retain_mesh=True);sc,info=geo.get(e);obj=e['object']
    if sc is not None:tri,T=geo.material_meshes[obj]
    else:
        tri,T=info;T=T.copy();init=T[0,:3,:3].copy();tri=tri@init.T;T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(init)
    return tri,T
def geometry(k,j):
    tri,T=extract(k,j);x,n=surface_samples(tri,130000);up=T[0,2,:3];ev=specs[k]['windows'][j];s=ev['side'][0].upper();sk=skins[s];base=np.load(specs[k]['input']['worker']);g=fk(base['local'],prior['parents'],base['world_transform']);b=ev.get('start',ev.get('begin'))
    p=(sk.points(g[b])*.001-T[b,:3,3])@T[b,:3,:3];tips=np.stack([p[z].mean(0) for z in sk.tip]);D=HERE/'partdata'/k;D.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(D/(str(j)+'.npz'),points=x[::14],normals=n[::14],pads=tips,up=up,tri=tri)
if __name__=='__main__':
    for k in ['organize_the_colorful_cups','hang_the_cup_on_rack_left_arm','hang_the_cup_on_rack_right_arm','watering_plants_right_arm']:
        for j in range(len(specs[k]['windows'])):geometry(k,j)

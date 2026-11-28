from screen import *
from scipy.spatial import cKDTree

def geometry(m,e):
 k=m['key'];name=e['object'];q=run/'a1-hoi-quality'/(Path(m['layout']).name if m.get('layout') else k)/'objects'/name
 if (q/'tri.npz').exists(): return np.load(q/'tri.npz')['tri'],np.load(q/'field.npz')['T']
 geom=Geometry(run,m);scene,TT=geom.get(e)
 if scene is None:return TT
 # For legacy replays reconstruct the contact mesh in its registered metric frame.
 from verify import triangles
 base=Path(m['original']);stage=Usd.Stage.Open(m['stage'])
 paths=read(base/'scene-check.json')['object_matrix_max_abs'] if (base/'scene-check.json').exists() else read(base/'retarget.json')['paths'].values()
 path=next(p for p in paths if name in p.split('/'));pr=stage.GetPrimAtPath(path);M=np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T
 tri=triangles(pr)@M[:3,:3].T+M[:3,3];inv=TT[0];return tri@inv[:3,:3].T+inv[:3,3],np.linalg.inv(TT)
def frames(k,name,side):
 m=read(run/'a1-recorded-camera/tasks'/k/'input.json');d=dict(np.load(src/'final'/k/'worker.npz'));h=Rig(run);g=h.fk(d['local'],d['world_transform'])
 e=next(x for x in windows(m) if x.get('object')==name and x['side'][0].upper()==side);b=e.get('begin',e.get('start'));end=e.get('end',e.get('end_exclusive'));tri,T=geometry(m,e)
 T=T.copy();xyz=tri.reshape(-1,3)@T[b,:3,:3].T+T[b,:3,3];w,p=pose(h,g,side);u=normal(h,g)[b]*(1 if side=='R' else -1);fwd=np.cross([0,0,1],normal(h,g)[b]);ctr=(xyz.min(0)+xyz.max(0))/2
 if name in ('tooth_paste','oo3d_object1'):
    P=np.unique(np.round(xyz,6),axis=0);ax=np.linalg.eigh(np.cov(P.T))[1][:,-1]; ctr=ctr+ax*((p[b]-ctr)@ax)
 elif name=='decanter':
    a=read(out/'screen.json')[k][0]['anchor'];ctr=np.array(a)
 print(k,name,'center',np.round(ctr,3),'relative at grasp (own side,forward) mm',np.round([(p[b]-ctr)@u*1000,(p[b]-ctr)@fwd*1000,(w[b]-ctr)@u*1000],1),'dimensions',np.round(np.ptp(xyz,axis=0),3),flush=True)
 return m,d,h,g,e,b,end,tri,T,ctr,u
if __name__=='__main__':
 for k,n,s in [('pour_redwine_right_arm','decanter','R'),('store_the_toothbrushes_part2','tooth_paste','R'),('stack_the_boxes_left_right','pick_object_right1','R'),('sort_the_rubbish_1l2r','pick_object_left','L'),('insert_the_flower_in_vase_right_arm','oo3d_object1','R')]:
    frames(k,n,s)

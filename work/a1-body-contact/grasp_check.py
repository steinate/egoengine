"""Measure actual distal-finger skin against the registered moving object throughout each hold."""
from body import *
from contact import skin_points
from verify import Geometry,triangles,Usd,UsdGeom,o3
from scipy.spatial.transform import Rotation
def surface(geom,e):
    name=e.get('object',e.get('link'))
    if name and geom.m['key'].startswith('sort_the_rubbish'):
        stage=Usd.Stage.Open(geom.m['stage'])
        p=stage.GetPrimAtPath('/World/'+name+'/Aligned')
        if p:
            xf=UsdGeom.Xformable(p);T=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(geom.n)])
            scale=T[0,:3,:3].copy();verts=(triangles(p)@scale.T).reshape(-1,3);T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(scale)
            tree=o3.t.geometry.RaycastingScene(nthreads=1)
            tree.add_triangles(verts.astype('f'),np.arange(len(verts),dtype='uint32').reshape(-1,3))
            return tree,np.linalg.inv(T)
    return geom.get(e)
def inspect_grasp(k,dst=None):
    if dst is None:dst=root/'final'/k
    d=dict(np.load(dst/'worker.npz'));motion=read(dst/'check.json')['worker']
    cfg=read(reg/k/'config.json');m=dict(cfg['views'][cfg['default_view']]['input'],key=k);geom=Geometry(run,m)
    g=h.fk(d['local'],d['world_transform']);n=len(g);events=[];cache={};cloth=None
    for e in cfg['interaction_windows']:
        if not isinstance(e,dict):raise ValueError(str(e))
        s=e['side'][0].upper();b=max(0,int(e.get('begin',e.get('start',0))));z=min(n,int(e.get('end_exclusive',e.get('end',n))))
        if z<=b:continue
        if s not in cache:
            dom=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'))['dom']
            cache[s]=[np.flatnonzero(dom==h.idx(s+'_'+finger+'3')) for finger in ('Thumb','Index','Mid','Ring','Pinky')]
        name=e.get('object',e.get('link','cloth'));digits=e.get('digits',[0,1,2,3,4])
        evt=dict(side=s,begin=b,end=z,object=name,mode=e.get('mode','hold'))
        try:
            positions=[skin_points(run,s,g[b:z],cache[s][j]) for j in digits]
            if 'vertex' in e:
                if cloth is None:
                    fit=read(Path(m['layout'])/'fit.json');cloth=Usd.Stage.Open(fit['source'])
                attr=UsdGeom.Mesh(cloth.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
                vertex=np.array([attr.Get(int(i)+1)[int(e['vertex'])] for i in d['source_frame'][b:z]])
                dist=[np.linalg.norm(p-vertex[:,None],axis=-1).min(1) for p in positions]
            else:
                tree,T=surface(geom,e);dist=[]
                for p in positions:
                    if tree is None:
                        tri,track=T;ds=[]
                        for i,v in enumerate(p):
                            M=track[i+b];vtx=tri.reshape(-1,3)@M[:3,:3].T+M[:3,3];field=o3.t.geometry.RaycastingScene(nthreads=1);field.add_triangles(vtx.astype('f'),np.arange(len(vtx),dtype='uint32').reshape(-1,3));ds.append(field.compute_distance(o3.core.Tensor(v.astype('f')),nthreads=1).numpy().min())
                        dist.append(ds);continue
                    X=p@T[b:z,None,:3,:3].squeeze(1).swapaxes(1,2)+T[b:z,None,:3,3]
                    ds=tree.compute_distance(o3.core.Tensor(np.ascontiguousarray(X,'f')),nthreads=1).numpy()
                    dist.append(ds.min(1))
            mm=1000*np.array(dist).T; nearest=mm.min(1);pair=np.sort(mm,axis=1)[:,min(1,len(digits)-1)]
            evt.update(near_p95_mm=float(np.percentile(nearest,95)),near_max_mm=float(nearest.max()),two_p95_mm=float(np.percentile(pair,95)),two_within_10mm=float((pair<=10).mean()),near_worst=b+int(np.argmax(nearest)),digit_p50_mm=np.median(mm,axis=0).tolist())
        except Exception as ex:evt['missing']=str(ex)
        events.append(evt)
    write(dst/'grasp.json',dict(worker=motion,events=events))
if __name__=='__main__':
    for k in sys.argv[1:]:
        try:inspect_grasp(k)
        except Exception as ex:print(k,repr(ex),flush=True)

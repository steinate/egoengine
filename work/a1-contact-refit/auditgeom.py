"""Read-only checks of the bone animation, moving mesh, camera and event timing behind each published clip."""
import sys,os,json,hashlib,traceback
from pathlib import Path
root=Path(__file__).resolve().parent;run=root.parent
rows=json.loads((run/'a1-grasp-audit-1126/batch.json').read_text());sys.argv[:]=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=3']

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(run/'a1-joint-replan/code'),str(run/'a1-slender-grip')]
from audit import Skin,fk
from verify import Geometry,Usd,UsdGeom,triangles,o3
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=np.load(run/'human41/output/worker-mocap-prior.npz');names=[n.split('/')[-1] for n in prior['names']]
tables=read(run/'a1-camera-release/tables.json')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def surface(geo,e):
    if geo.m['key'].startswith('sort_the_rubbish'):
        st=Usd.Stage.Open(geo.m['stage']);p=st.GetPrimAtPath('/World/'+e['object']+'/Aligned')
        if p:
            xf=UsdGeom.Xformable(p);T=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(geo.n)])
            scale=T[0,:3,:3].copy();verts=(triangles(p)@scale.T).reshape(-1,3);T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(scale)
            tree=o3.t.geometry.RaycastingScene(nthreads=1);tree.add_triangles(verts.astype('f'),np.arange(len(verts),dtype='uint32').reshape(-1,3))
            return tree,np.linalg.inv(T)
    return geo.get(e)
def runs(mask,ids,atleast=1):
    ix=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [[int(ids[a]),int(ids[b-1])] for a,b in zip(ix[::2],ix[1::2]) if b-a>=atleast]
def ranges(v,th,fr,minimum=4):return runs(v>th,fr,minimum)
def tensor(a):return o3.core.Tensor(np.ascontiguousarray(a,dtype='f'))
def objtree(v,faces):
    sc=o3.t.geometry.RaycastingScene(nthreads=1);sc.add_triangles(tensor(v),o3.core.Tensor(np.ascontiguousarray(faces,dtype='uint32')));return sc
def raycross(sc,x,edges):
    a=x[edges[:,0]];d=x[edges[:,1]]-a
    u=sc.cast_rays(tensor(np.column_stack([a,d])),nthreads=1)['t_hit'].numpy()
    hit=(u>0)&(u<1);return int((np.minimum(u[hit],1-u[hit])*np.linalg.norm(d[hit],axis=1)>.0025).sum())

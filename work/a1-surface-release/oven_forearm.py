"""Check the rendered right forearm sleeve triangles against the oven housing throughout ingestion."""
from fit_surface import *
from pxr import UsdSkel
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input']
p=run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd';st=Usd.Stage.Open(str(p));rootprim=UsdSkel.Root(st.GetPrimAtPath('/Worker'));cache=UsdSkel.Cache();cache.Populate(rootprim,Usd.PrimDefaultPredicate);sk=UsdSkel.Skeleton(st.GetPrimAtPath('/Worker/Worker'));jn=list(sk.GetJointsAttr().Get());short=[str(q).split('/')[-1] for q in jn];inv=np.linalg.inv(np.asarray(sk.GetBindTransformsAttr().Get()).transpose(0,2,1))
z=np.load(root/'smooth'/k/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform']);assert short==names
sc,H=shell_geometry(m);out={};ts=np.arange(100,321)
for prim in st.Traverse():
 if 'Field_Jacket' not in str(prim.GetPath()) or not prim.IsA(UsdGeom.Mesh):continue
 mesh=UsdGeom.Mesh(prim);s=cache.GetSkinningQuery(prim);ii,ww=s.ComputeJointInfluences();w=np.asarray(ww).reshape(-1,s.GetNumInfluencesPerComponent());jj=np.array([jn.index(q) for q in s.GetJointOrder() or jn])[np.asarray(ii).reshape(w.shape)]
 G=np.asarray(s.GetGeomBindTransform()).T;v=np.array(mesh.GetPointsAttr().Get())@G[:3,:3].T+G[:3,3];loc=((inv[jj,:3,:3]@v[:,None,:,None])[...,0]+inv[jj,:3,3])*.01
 ix=np.flatnonzero(np.array([str(n).startswith('R_') and any(s in str(n) for s in ['Forearm','Hand']) for n in short])[jj].__mul__(w).sum(1)>.44);c=np.array(mesh.GetFaceVertexCountsAttr().Get());faces=np.array(mesh.GetFaceVertexIndicesAttr().Get());tri=[]
 for start,n in zip(np.r_[0,np.cumsum(c[:-1])],c):
    ss=faces[start:start+n]
    if np.isin(ss,ix).all():tri.extend([[ss[0],ss[h],ss[h+1]] for h in range(1,n-1)])
 if not tri:continue
 tri=np.searchsorted(ix,np.asarray(tri));eds=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
 counts=[]
 for f in ts:
    M=g[f,jj[ix]];wp=(((M[:,:,:3,:3]@loc[ix,:,:,None])[...,0]+M[:,:,:3,3])*w[ix,:,None]).sum(1);pts=wp@H[f,:3,:3].T+H[f,:3,3];ds=sc.compute_distance(tensor(pts),nthreads=1).numpy();ed=eds[ds[eds].min(1)<.035];counts.append(raycross(sc,pts,ed) if len(ed) else 0)
 out[str(prim.GetPath())]={'triangles':len(tri),'frames':[int(ts[0]),int(ts[-1])],'crossings':runs(np.array(counts)>=4,ts,4),'peak_qualified_edges':max(counts)}
assert out
(root/'sleeve-oven.json').write_text(json.dumps(out));print(out)

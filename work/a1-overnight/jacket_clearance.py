"""Fit the original jacket surface over skinned torso triangles, without moving hand/body geometry or changing topology."""
from wardrobe_ray import *
from body_path import shape, spine
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.sparse import coo_matrix
from pxr import Vt
V0='overnight_table_polish'
VARIANT='overnight_jacket_clearance'
def triangles(mesh):
    n=np.asarray(mesh.GetFaceVertexCountsAttr().Get());i=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());at=np.r_[0,np.cumsum(n)[:-1]]
    return np.concatenate([np.stack([i[j],i[j+l],i[j+l+1]],1) for l in range(1,n.max()-1) for j in [at[n>l+1]]])
def setup(k):
    src=worker_path(k,V0);z=dict(np.load(src));G=fk(z['local'],prior['parents'],z['world_transform'])
    spec=importlib.util.spec_from_file_location('recorded_worker_binding',run/'a1-camera-release/worker_skin.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    st=Usd.Stage.CreateInMemory();skin=mod.bind_worker(run,st,z,full_body=True)
    native=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'));cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(native.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate);joints=list(UsdSkel.Skeleton(native.GetPrimAtPath('/Worker/Worker')).GetJointsAttr().Get())
    layers={}
    for prim in st.Traverse():
        if prim.GetName() not in ('CC_Base_Body','Field_Jacket') or not prim.IsA(UsdGeom.Mesh):continue
        m=UsdGeom.Mesh(prim);M=np.asarray(m.ComputeLocalToWorldTransform(0)).T;tri=triangles(m)
        base=native.GetPrimAtPath(str(prim.GetPath())[6:]);query=cache.GetSkinningQuery(base);ids,weights=query.ComputeJointInfluences();w=np.asarray(weights).reshape(-1,query.GetNumInfluencesPerComponent());ids=np.asarray(ids).reshape(w.shape);jj=[str(a).split('/')[-1] for a in query.GetJointOrder() or joints]
        keep=(np.array([('Spine' in p or 'Clavicle' in p) for p in jj])[ids]*w).sum(1)
        layers[prim.GetName()]=(m,M,tri,keep)
    return src,z,G,skin,layers,st
def coords(layer):
    m,M,_,_=layer
    return np.asarray(m.GetPointsAttr().Get())@M[:3,:3].T+M[:3,3]
def deform(k=K,test=False):
    src,z,G,skin,layers,stage=setup(k);bj=layers['CC_Base_Body'];jk=layers['Field_Jacket'];btri=bj[2][bj[3][bj[2]].mean(1)>.77];jtri=jk[2][jk[3][jk[2]].mean(1)>.22]
    vertex=np.unique(btri);frames=[265] if test else range(len(G));offset=[];diagnostics=[];jcount=len(jk[3])
    for f in frames:
        skin(f);body=coords(bj);jacket=coords(jk);Q=G[f,spine,:3,:3]@shape['chest'].T;axis=Q[:,2];origin=G[f,spine,:3,3]
        def radial(v):
            dv=v-origin;d=dv-(dv@axis)[:,None]*axis;return d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        pts=np.concatenate([body[vertex],body[btri].mean(1)])
        dirs=radial(pts);jdirs=radial(jacket);rays=np.c_[pts+.075*dirs,-dirs]
        tree=cKDTree(jacket);links=tree.query_pairs(.012,output_type='ndarray')
        edge=np.concatenate([jtri[:,[0,1]],jtri[:,[0,2]],jtri[:,[1,2]],links])
        l,r=np.concatenate((edge,edge[:,::-1])).T
        allowed=jk[3]>.08
        shift=np.zeros(jcount)
        for i in range(5):
            sc=objtree(jacket+shift[:,None]*jdirs,jtri)
            res=sc.cast_rays(tensor(rays),nthreads=2);depth=res['t_hit'].numpy()-.075
            hit=(depth>-.0006)&(depth<.021)
            if i==0:initial=int((hit&(depth>0)).sum())
            if not hit.any():break
            face=jtri[res['primitive_ids'].numpy()[hit].astype('i8')]
            change=np.zeros(jcount)
            for col in face.T:np.maximum.at(change,col,np.maximum(0,depth[hit]+.0012))
            for _ in range(3):np.maximum.at(change,r,.71*change[l])
            shift+=change*allowed
            shift=np.minimum(shift,.021)
        displacement=shift[:,None]*jdirs
        local=displacement@np.linalg.inv(jk[1][:3,:3]).T
        offset.append(local.astype('f4'));diagnostics.append([f,initial,int((hit&(depth>.001)).sum()),float(shift.max())])
        if test or f%55==0:print(f,diagnostics[-1],flush=True)
    if test:
        m=jk[0];v=np.asarray(m.GetPointsAttr().Get())+offset[0];m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v.astype('f4')))
        cam=HERE/'media'/V0/k/specs[k]['view']/'extrinsics.npz';cal=np.load(cam);ct=np.broadcast_to(cal['T_world_from_camera_usd'],(len(G),4,4))[f];fx,fy,cx,cy=np.broadcast_to(cal['K_fx_fy_cx_cy'],(len(G),4))[f]
        pix=np.array([[61,207],[60,214],[68,219],[52,202],[57,189],[74,206]])
        rd=np.c_[(pix[:,0]+.5-cx)/fx,-(pix[:,1]+.5-cy)/fy,-np.ones(len(pix))]@ct[:3,:3].T;ray=np.c_[np.broadcast_to(ct[:3,3],rd.shape),rd]
        def first(layer):return objtree(coords(layer),layer[2]).cast_rays(tensor(ray),nthreads=2)['t_hit'].numpy()
        print('jacket mm outside skin on validation rays',1000*(first(bj)-first(jk)));return
    raw=np.stack(offset);ids=np.flatnonzero(np.max(np.linalg.norm(raw,axis=2),axis=0)>1e-6)
    # Dilation only in time, applied along each vertex's locally estimated displacement direction.
    raw=raw[:,ids];mag=np.linalg.norm(raw,axis=2,keepdims=True);sm=gaussian_filter1d(maximum_filter1d(mag,5,axis=0),1.,axis=0)
    smooth=gaussian_filter1d(raw,1.,axis=0);smooth*=np.maximum(sm,mag)/np.maximum(np.linalg.norm(smooth,axis=2,keepdims=True),1e-8)
    out=folder/VARIANT/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**z,jacket_vertex_ids=ids.astype('i4'),jacket_local_offsets=smooth.astype('f4'))
    cfg=read(src.with_name('config.json'));cfg.update(parent=V0,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),jacket_fit=dict(vertex_count=len(ids),diagnostics=diagnostics,solver_sha256=sha(__file__),units='native jacket mesh local units, vertex order unchanged'))
    (out/'config.json').write_text(json.dumps(cfg));print('written',len(frames),len(ids),flush=True)
if __name__=='__main__':deform(test='--probe' in sys.argv)

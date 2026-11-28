"""Check left palm/fingers per frame against the rendered mesh set, cloth and table."""
import ctypes,hashlib,json,sys
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdSkel,Gf,Vt,Sdf
from worker_skin import bind_worker
folder=Path(__file__).resolve().parent;run=folder.parent;task=(folder/sys.argv[2] if len(sys.argv)>2 else folder)/'tasks'/sys.argv[1]
m=json.loads((task/'input.json').read_text());fit=json.loads((Path(m['layout'])/'fit.json').read_text());stage=Usd.Stage.Open(m['stage']);stage.SetEditTarget(stage.GetSessionLayer());data=dict(np.load(m['worker']))
sleeve=m.get('ego_mesh')=='left_sleeve'
pose=bind_worker(run,stage,data,left_forearm_only=not sleeve,left_sleeve=sleeve,sleeve_start=m.get("sleeve_start",.25))
bind=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
sk=UsdSkel.Skeleton(bind.GetPrimAtPath('/Worker/Worker'));cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(bind.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
lib=ctypes.CDLL(str(folder/'visibility.so'));ptr=np.ctypeslib.ndpointer
lib.draw.argtypes=[ptr('float64',flags='C_CONTIGUOUS'),ptr('int32',flags='C_CONTIGUOUS'),ptr('uint8',flags='C_CONTIGUOUS'),ctypes.c_int,ptr('float64',flags='C_CONTIGUOUS'),ptr('float32',flags='C_CONTIGUOUS'),ptr('uint8',flags='C_CONTIGUOUS'),ptr('float32',flags='C_CONTIGUOUS')];lib.draw.restype=None
def triangles(mesh):
    idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());n=np.asarray(mesh.GetFaceVertexCountsAttr().Get());start=np.cumsum(np.r_[0,n[:-1]])
    faces=[]
    for j in range(1,n.max()-1):
        b=start[n>j+1];faces.extend([np.stack([idx[b],idx[b+j],idx[b+j+1]],1)])
    t=np.concatenate(faces);return np.ascontiguousarray(t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])],dtype='int32')
worker=[]
for pr in Usd.PrimRange(stage.GetPrimAtPath('/World/Worker')):
    if not pr.IsA(UsdGeom.Mesh):continue
    mesh=UsdGeom.Mesh(pr)
    if mesh.ComputeVisibility()=='invisible':continue
    tri=triangles(mesh);old=bind.GetPrimAtPath(str(pr.GetPath()).removeprefix('/World'));skin=cache.GetSkinningQuery(old);ji,jw=skin.ComputeJointInfluences();n=skin.GetNumInfluencesPerComponent();w=np.array(jw).reshape(-1,n);ii=np.array(ji).reshape(w.shape)
    names=[str(x).split('/')[-1] for x in (skin.GetJointOrder() or sk.GetJointsAttr().Get())]
    def category(b):
        if b.startswith('L_'):
            if 'Thumb' in b:return 7
            if any(s in b for s in ('Index','Mid','Ring','Pinky')):return 8
            if 'Hand' in b:return 1
            if 'Forearm' in b or (sleeve and ('Upperarm' in b or 'ElbowShareBone' in b) and 'Field_Jacket' in str(pr.GetPath())):return 2
        if b.startswith('R_'):return 3
        return 4
    # Label each triangle using summed joint influence across its three corners.
    bone=np.asarray([category(b) for b in names])[ii]
    scores=np.stack([((bone==c)*w).sum(1)[tri].sum(1) for c in [1,2,3,4,7,8]],1)
    hand_scores=scores[:,[0,4,5]]
    coarse=np.column_stack([hand_scores.sum(1),scores[:,1:4]]).argmax(1)
    tags=(coarse+1).astype('u1')
    tags[coarse==0]=np.asarray([1,7,8],dtype='u1')[hand_scores[coarse==0].argmax(1)]
    M=np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    worker.append((mesh,tri,tags,M))
source=Usd.Stage.Open(fit['source']);source_cloth=UsdGeom.Mesh(source.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
cloth=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Cloth'));ct=triangles(cloth);cm=np.asarray(cloth.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
table=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Table'));tv=np.asarray(table.GetPointsAttr().Get());tf=triangles(table);moves=np.load(Path(m['layout'])/'motion.npz')['/World/Table']
z=np.load(task/'extrinsics.npz');T=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy'];W,H=640,360
depth=np.zeros((H,W),'f');hand=depth.copy();ids=np.zeros((H,W),'u1');rows=[];digest=hashlib.sha256()
samples=np.arange(0,len(T),int(sys.argv[3]) if len(sys.argv)>3 else 1)
inspect_frames=__import__('os').environ.get('FOLD_FRAMES')
if inspect_frames:samples=np.array([int(n) for n in inspect_frames.split(',')])
connect=sleeve and not inspect_frames
if connect:
    from scipy.ndimage import label
    isolated_depth=depth.copy();isolated_ids=ids.copy();isolated_hand=hand.copy();detached=[]
    left_masks=[np.isin(tags,[1,2,7,8]) for mesh,tri,tags,M in worker]
for i in samples:
    depth.fill(0);ids.fill(0);hand.fill(0);pose(i)
    def draw(vertices,faces,tags,world):
        c=T[i]@world;points=np.ascontiguousarray(vertices@c[:3,:3].T+c[:3,3],dtype='float64')
        lib.draw(points,faces,tags,len(faces),np.ascontiguousarray(K[i],dtype='float64'),depth,ids,hand)
    if connect:isolated_depth.fill(0);isolated_ids.fill(0);isolated_hand.fill(0)
    for ix,(mesh,tri,tags,M) in enumerate(worker):
        vertices=np.asarray(mesh.GetPointsAttr().Get());draw(vertices,tri,tags,M)
        if connect:
            mask=left_masks[ix];c=T[i]@M;points=np.ascontiguousarray(vertices@c[:3,:3].T+c[:3,3],dtype='float64')
            lib.draw(points,tri[mask],tags[mask],int(mask.sum()),np.ascontiguousarray(K[i],dtype='float64'),isolated_depth,isolated_ids,isolated_hand)
    if connect:
        comp,n=label(isolated_ids>0,structure=np.ones((3,3)))
        border=np.unique(np.r_[comp[0],comp[-1],comp[:,0],comp[:,-1]])
        finger=np.isin(isolated_ids,[1,7,8])
        if not np.any(np.isin(comp[finger],border[border!=0])):detached.append(i)
    source_points=np.asarray(source_cloth.Get(int(data['source_frame'][i])+1));digest.update(source_points.tobytes())
    draw(source_points,ct,np.full(len(ct),5,'u1'),cm);draw(tv,tf,np.full(len(tf),6,'u1'),moves[i])
    if inspect_frames:
        from PIL import Image
        palette=np.array([[185,185,185],[240,185,139],[68,86,164],[110,97,158],[220,20,45],[70,120,82],[120,119,114],[239,177,119],[242,197,143]],'u1')
        Image.fromarray(palette[ids]).save(task/('mask-%04d.png'%i))
    footprint=hand>0;row=np.bincount(ids[footprint],minlength=9)
    rows.append([int(footprint.sum()),int(row[1]+row[7]+row[8]),*map(int,row[2:7]),int((ids==4).sum()),int(row[1]),int(row[7]),int(row[8])])
    if i%300==0:print(m['key'],i,flush=True)
if inspect_frames:sys.exit()
rows=np.asarray(rows);assert np.all(rows[:,0]==rows[:,1:7].sum(1))
if len(sys.argv)>3:
    np.savez_compressed(task/'visibility-sparse.npz',frames=samples,pixels=rows);sys.exit()
np.savez_compressed(task/'visibility.npz',columns=['hand_in_frame','visible_left_skin','left_sleeve','right_arm','proximal_body','cloth','table','proximal_body_anywhere','palm','thumb','other_digits'],pixels=rows)
summary=dict(frames=len(rows),cloth_points_sha256=digest.hexdigest(),hand_outside=np.flatnonzero(rows[:,0]==0).tolist(),in_frame_fully_hidden=np.flatnonzero((rows[:,0]>0)&(rows[:,1]==0)).tolist(),proximal_on_hand_frames=int((rows[:,4]>0).sum()),proximal_on_hand_max_px=int(rows[:,4].max()),proximal_anywhere_max_px=int(rows[:,7].max()),visible_min=int(rows[:,1].min()),visible_median=float(np.median(rows[:,1])))
if connect:summary['disconnected_from_frame_edge']=detached
(task/'visibility.json').write_text(json.dumps(summary));print(summary,flush=True)

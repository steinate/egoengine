"""Replay both native hand skins and measure contact against the recorded target."""
import sys
from pathlib import Path
folder = Path(__file__).resolve().parent
args = sys.argv[1:]
sys.path.insert(0,str(folder.parent/'a1-contact-refit'))
from auditgeom import *
from audit import hits
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.distance import pdist
from functools import lru_cache

prior = dict(prior)  # Worker processes must not share an open ZIP file offset.
specs=read(folder/'inventory.json')
directions=np.array([[a,b,c] for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if (a,b,c)!=(0,0,0)]).T
skins={s:Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s) for s in 'LR'}
def response(k,e,variant=None):
    if k=="open_the_microwave_right_arm_part2" and variant=="outward_push":return "push"
    if k=='close_the_pot':return 'lid grip or guided press'
    if e.get('mode') in ('press','push','fold') or k.startswith(('close_the_microwave','push_the_storagefurniture')):return 'push'
    if 'vertex' in e:return 'cloth pinch'
    if k.startswith(('pull_the_storage','open_the_microwave','open_the_laptop','open_the_trashcan')):return 'edge or hook'
    return 'opposition'

def crossings(points,sk,g,side):
    bounds=points@g[names.index(side+'_Hand'),:3,:3]@directions
    extent=[(bounds[ii].min(0),bounds[ii].max(0)) for ii in sk.digit]
    return [str(i)+str(j) for i,j in combinations(range(5),2)
            if not np.any((extent[i][1]<extent[j][0])|(extent[j][1]<extent[i][0]))
            and hits(points[sk.faces[i]],points[sk.faces[j]])]

original_surface=surface
def surface(geo,e):
    scene,data=original_surface(geo,e)
    if scene is not None:return scene,data
    triangles_world0,transforms=data
    transforms=np.asarray(transforms,dtype=float).copy()
    initial=transforms[0,:3,:3].copy()
    rotations=transforms[:,:3,:3]@np.linalg.inv(initial)
    if np.max(abs(rotations.transpose(0,2,1)@rotations-np.eye(3)))>2.e-5 or np.min(np.linalg.det(rotations))<.9999:
        return None,data
    points=triangles_world0.reshape(-1,3)@initial.T
    transforms[:,:3,:3]=rotations
    return objtree(points,np.arange(len(points)).reshape(-1,3)),np.linalg.inv(transforms)

def target_for(geo,e,z):
    if 'vertex' in e:
        stage=Usd.Stage.Open(read(Path(geo.m['layout'])/'fit.json')['source'])
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
        idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        # Restrict to the local material neighborhood of the recorded cloth vertex.
        ring=np.array([e['vertex']])
        for _ in range(2):ring=np.unique(idx[np.isin(idx,ring).any(1)])
        faces=idx[np.isin(idx,ring).all(1)];points=mesh.GetPointsAttr()
        def cloth(f, stage=stage):
            xyz=np.asarray(points.Get(int(z['source_frame'][f])+1))
            return objtree(xyz,faces),np.eye(4)
        return cloth
    tree,inv=surface(geo,e)
    if tree is not None:return lambda f:(tree,inv[f])
    tri,tr=inv;ix=np.arange(tri.size//3).reshape(-1,3)
    return lambda f:(objtree(tri.reshape(-1,3)@tr[f,:3,:3].T+tr[f,:3,3],ix),np.eye(4))

def contact(points,sk,tree,M,action):
    ids=np.concatenate(sk.tip);p=(points[ids]*.001)@M[:3,:3].T+M[:3,3];res=tree.compute_closest_points(tensor(p),nthreads=1)
    q=res['points'].numpy();norm=res['primitive_normals'].numpy();ds=np.linalg.norm(p-q,axis=1)*1000
    split=np.cumsum([len(v) for v in sk.tip]);start=0;patches=[]
    for end in split:
        near=np.flatnonzero(ds[start:end]<=3.5)+start;start=end
        if len(near)<3 or np.max(np.ptp(q[near],axis=0))<.0015:patches.append(None);continue
        j=near[np.argmin(abs(ds[near]-1.2))]
        # Orient the normal toward the digit even where triangle winding is inconsistent.
        n=norm[j].copy()
        if n@(p[j]-q[j])<0:n=-n
        patches.append((q[j],n))
    pairs=[]
    if patches[0] is not None:
        a,na=patches[0]
        for j,other in enumerate(patches[1:],1):
            if other is None:continue
            b,nb=other;ab=unit(b-a)
            if na@nb < -.3 and ((na@ab<-.1 and nb@ab>.1) or action=='cloth pinch'):pairs.append(j)
    return len(pairs),sum(v is not None for v in patches),round(float(ds.min()),1)

def review(k,variant='before'):
    row=specs[k];m=row['input'];p=Path(m['worker']) if variant=='before' else folder/('candidate' if variant=='after' else variant)/k/'worker.npz'
    sha_now=sha(p)
    if variant=='before':assert sha_now==row['sha'],str(p)
    dest=folder/variant;dest.mkdir(exist_ok=True);output=dest/(k+'.json')
    if output.exists() and read(output).get('sha256')==sha_now and not any('geometry_error' in e for e in read(output)['events']):return
    z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);assert len(g)==row['frames']
    geo=Geometry(run,dict(m,key=k));events=[];cross={}
    for side in 'LR':
        sk=skins[side];frames=[sk.points(M) for M in g]
        cross[side]=[[i,pairs] for i,(P,M) in enumerate(zip(frames,g)) if (pairs:=crossings(P,sk,M,side))]
        for j,e in enumerate(row['windows']):
            if e['side'][0].upper()!=side:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mode=response(k,e,variant)
            ev=dict(index=j,side=side,action=mode,start=a,end=b);events.append(ev)
            try:
                target=target_for(geo,e,z)
                samples=[contact(frames[f],sk,*target(f),mode) for f in range(a,b)]
                ev.update(missing_opposition=[a+i for i,v in enumerate(samples) if v[0]==0],
                          missing_patch=[a+i for i,v in enumerate(samples) if v[1]==0],max_min_pad_gap_mm=max(v[2] for v in samples))
            except Exception as ex:ev['geometry_error']=repr(ex)
    out=dict(key=k,sha256=sha_now,frames=len(g),cross=cross,events=events)
    tmp=output.with_suffix('.part');tmp.write_text(json.dumps(out,separators=(',',':')));tmp.replace(output)
    print(k,sum(map(len,cross.values())),flush=True)

def safe(job):
    try:review(*job)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    version=args[0]; keys=args[1:] or list(specs)
    with ProcessPoolExecutor(max_workers=8) as pool:list(pool.map(safe,[(k,version) for k in keys]))

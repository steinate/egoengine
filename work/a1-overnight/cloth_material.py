"""Trace candidate free hems through the original deformable garment and verify the full garment."""
from qualification import *
from patchaudit import patches
from scipy import sparse as sp
from scipy.sparse.csgraph import dijkstra
import os

def accessible_edge(xs,faces,edges,boundary,source,dist,height):
    # A locally folded ridge can be pinched from above when the original vertex
    # lies far from a garment hem. Both sides must have room at first contact.
    initial=xs[0]
    remote=np.linalg.norm(initial[edges].mean(1)-initial[source],axis=1)>.11
    centers=xs[:,edges].mean(2)
    follow=centers-xs[:,source,None]
    drift=np.linalg.norm(follow-follow[0],axis=2).max(0)
    upright=np.abs(unit(initial[edges[:,1]]-initial[edges[:,0]])[:,2])
    seam=np.isin(edges[:,0],boundary.ravel())&np.isin(edges[:,1],boundary.ravel())
    lift=centers[0,:,2]-height
    # Interior candidates need space for two pads around the same raised fold.
    select=(~remote)&(drift<.058)&(dist<.15)&(seam|((lift>.008)&(upright<.8)))
    cand=np.flatnonzero(select)
    if not len(cand):raise ValueError('No elevated crease or reachable hem on the moving cloth panel')
    sc=objtree(initial,faces);best=None
    for ix in cand:
        pair=edges[ix];c=centers[0,ix];span=unit(initial[pair[1]]-initial[pair[0]])
        lateral=np.cross(span,[0.,0.,1.])
        if np.linalg.norm(lateral)<.18:continue
        lateral=unit(lateral);vertical=unit(np.cross(span,lateral))
        scores=[]
        for angle in np.linspace(0,np.pi,12,endpoint=False):
            axis=np.cos(angle)*lateral+np.sin(angle)*vertical
            pp=c+np.outer([-.007,.007],axis)
            free=sc.compute_distance(tensor(pp),nthreads=1).numpy()
            scores.append(min(float(free.min()),float(pp[:,2].min()-height)))
        gap=max(scores)
        score=240*max(0,.0048-gap)+dist[ix]+2*drift[ix]+max(0,.008-lift[ix])
        if best is None or score<best[0]:best=(score,ix,gap)
    if best is None:raise ValueError('No accessible opposed approach')
    _,idx,gap=best
    return edges[idx],dict(source_vertex=int(source),geodesic_mm=float(dist[idx]*1000),open_pad_clearance_mm=round(gap*1000,2),initial_table_clearance_mm=round(lift[idx]*1000,2),maximum_relative_excursion_mm=round(drift[idx]*1000,2))

def choose_hem(k,j,stage,faces,edges,boundary,z):
    e=specs[k]['windows'][j];a=e['begin'];b=e['end'];source=e['vertex'];points=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
    sample=np.unique(np.linspace(a,b-1,min(b-a,31)).astype(int));xs=np.stack([np.asarray(points.Get(int(z['source_frame'][f])+1)) for f in sample]);v=xs[0]
    cost=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    graph=sp.coo_matrix((cost,(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr()
    path=dijkstra(graph+graph.T,directed=False,indices=int(source))
    if os.environ.get('A1_CLOTH_VARIANT')=='overnight_crease':
        return accessible_edge(xs,faces,edges,boundary,source,path[edges].min(1),np.median(np.asarray(tables[k]['corners'])[:,2]))
    u,vv=boundary.T;dist=np.minimum(path[u],path[vv])
    if not np.isfinite(dist).any():raise ValueError('No connected garment hem')
    center=xs[:,boundary].mean(2);ds=np.linalg.norm(center-xs[:,source,None],axis=2);relative=(center-xs[:,source,None])-(center[0]-xs[0,source])
    cost2=dist+np.quantile(np.linalg.norm(relative,axis=2),.85,axis=0)+ds.max(0)*.3
    threshold=min(.175,max(.07,float(np.min(dist))+.038))
    valid=(dist<=threshold)&(ds.max(0)<.21)
    if not valid.any():raise ValueError('No edge on a sufficiently close and co-moving cloth panel')
    idx=np.argmin(np.where(valid,cost2,np.inf))
    return boundary[idx],dict(source_vertex=source,geodesic_mm=float(dist[idx]*1000),max_source_distance_mm=1000*ds[:,idx].max(),maximum_relative_excursion_mm=float(1000*np.linalg.norm(relative[:,idx],axis=1).max()))

def verify_full(k,events):
    v=os.environ.get('A1_CLOTH_VARIANT','overnight_hem');cfg=read(folder/v/k/'config.json');src=folder/v/k/'worker.npz';z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform'])
    stage=Usd.Stage.Open(read(Path(specs[k]['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));faces=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);attr=me.GetPointsAttr()
    counts=[];indices={}
    for j,e in enumerate(events):
        sk=skins[e['side'][0].upper()];s=e['side'][0].upper()
        if s not in indices:
            fs=np.concatenate(sk.faces);indices[s]=np.unique(np.sort(np.r_[fs[:,[0,1]],fs[:,[0,2]],fs[:,[1,2]]],axis=1),axis=0)
        hand_edges=indices[s];collision=[]
        for f in range(e['begin'],e['end']):
            vtx=np.asarray(attr.Get(int(z['source_frame'][f])+1));tree=objtree(vtx,faces);P=sk.points(g[f])*.001
            near=tree.compute_distance(tensor(P),nthreads=1).numpy();ed=hand_edges[near[hand_edges].min(1)<.014]
            collision.append(len(ed)>0 and raycross(tree,P,ed)>=3)
        counts.append(dict(event=j,overlap_spans=spans(collision,3)))
    cfg['whole_garment']=counts;(folder/v/k/'config.json').write_text(json.dumps(cfg))
    return counts

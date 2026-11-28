"""Resolve intersections against every recorded garment triangle, preserving the two selected material-pad anchors."""
from cloth_edge_fit import *
from scipy.ndimage import gaussian_filter1d
import cloth_witness,cloth_relative
VARIANT='overnight_sheet_projection'
def solve_frame(G,sk,s,tree,garment,tri,edges,labels,edge,pinch,table):
    hand=names.index(s+'_Hand');digits=[names.index(s+'_'+d+'1') for d in DIGITS]
    P=sk.points(G)*.001;W=G[hand,:3,3];centers=G[digits,:3,3];anchor=garment[edge].mean(0)
    ids=[];goals=[]
    for digit in (0,pinch):
        outer=sk.tip[digit];ii=outer[np.argmin(np.linalg.norm(P[outer]-anchor,axis=1))];ids.append(ii);goals.append(P[ii]-anchor)
    res=np.zeros(21);best=None
    def posed(par):
        q=P.copy()
        for d,j in enumerate(digits):
            ii=np.flatnonzero(labels==d);q[ii]=(P[ii]-centers[d])@R.from_rotvec(par[6+3*d:9+3*d]).as_matrix().T+centers[d]
        return (q-W)@R.from_rotvec(par[3:6]).as_matrix().T+W+par[:3]
    for iteration in range(20):
        p=posed(res);v=p[edges[:,1]]-p[edges[:,0]]
        ans=tree.cast_rays(tensor(np.c_[p[edges[:,0]],v]),nthreads=1);h=ans['t_hit'].numpy()
        depth=np.minimum(h,1-h)*np.linalg.norm(v,axis=1);hits=np.flatnonzero(depth>.00042)
        top,eq=table;table_in=np.minimum(-(p[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-p[:,2])
        gaps=p[ids]-(anchor+goals);cost=3.0*(depth>.00065).sum()+1600*np.maximum(depth[hits],0).sum()+7*np.linalg.norm(gaps,axis=1).sum()*1000+3*max(0.,table_in.max()*1000-.4)**2
        if best is None or cost<best[0]:best=cost,res.copy(),len(hits)
        if not len(hits) and max(table_in)<.0004:break
        indices=[];directions=[];target=[];weights=[]
        def add(ix,normal,distance,weight):
            indices.append(np.asarray(ix));directions.append(normal);target.append(distance);weights.append(np.broadcast_to(weight,len(ix)))
        if len(hits):
            hits=hits[np.argsort(depth[hits])[-160:]]
            face=ans['primitive_ids'].numpy()[hits].astype(int)
            normal=ans['primitive_normals'].numpy()[hits]
            a,b=edges[hits].T;off=garment[tri[face,0]];pa=((p[a]-off)*normal).sum(1);pb=((p[b]-off)*normal).sum(1)
            # Keep the larger connected part of each phalanx/palm on its current side of each sheet.
            center=np.stack([np.median(p[labels==d],axis=0) if np.any(labels==d) else W for d in range(6)])
            pm=center[labels[a]];sign=np.where(((pm-off)*normal).sum(1)>=0,1.,-1.)
            choice=np.where(pa*sign<pb*sign,a,b);dist=np.minimum(pa*sign,pb*sign)
            add(choice,normal*sign[:,None],np.minimum(.006,.00055-dist),1.)
        bad=np.flatnonzero(table_in>.0001)
        if len(bad):add(bad,np.broadcast_to([0.,0.,1.],(len(bad),3)),np.minimum(.012,table_in[bad]+.0003),1.6)
        for i in range(3):add(ids,np.broadcast_to(np.eye(3)[i],(2,3)),-gaps[:,i],5.2)
        ix=np.concatenate(indices);norm=np.concatenate(directions);dst=np.concatenate(target);ww=np.concatenate(weights);J=np.zeros((len(ix),21))
        J[:,:3]=norm;J[:,3:6]=np.cross(p[ix]-W-res[:3],norm)
        for d in range(5):
            idx=labels[ix]==d;J[idx,6+3*d:9+3*d]=np.cross(p[ix[idx]]-centers[d],norm[idx])
        # Solve in millimetres with explicit small wrist and digital rotation priors.
        scale=np.r_[np.repeat(.0035,3),np.repeat(.055,18)];J=J*scale*1000*ww[:,None]
        A=J.T@J+np.eye(21)*2.8;rhs=J.T@(dst*ww*1000)-.15*res/scale;step=np.linalg.solve(A,rhs)*scale
        res=np.clip(res+.65*step,np.r_[[ -.022]*3,[-.45]*18],np.r_[[.022]*3,[.45]*18])
    return best
def fit_task(k,accessible=False):
    variant='overnight_accessible_projection' if accessible else VARIANT
    parent='overnight_accessible_hem' if accessible else 'overnight_cloth_folds';src=worker_path(k,parent);cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].copy();n=len(x);fr=np.arange(n)
    orig=specs[k]['windows'];windows=cfg['selected_windows'];stage=Usd.Stage.Open(read(Path(specs[k]['input']['layout'])/'fit.json')['source'])
    me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));attr=me.GetPointsAttr();tri=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);C=np.array(tables[k]['corners']);table=(np.median(C[:,2]),ConvexHull(C[:,:2]).equations);summary=[]
    for j,e in enumerate(windows):
        options=cfg['events'][j]
        if not options.get('vertices'):continue
        a,b=e['begin'],e['end'];s=e['side'][0].upper();w=names.index(s+'_Hand');sk=skins[s];G=fk(x,prior['parents'],z['world_transform']);W=G[:,w]
        topo=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(topo[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        labels=np.full(len(sk.points(G[a])),5)
        for i,ix in enumerate(sk.digit):labels[ix]=i
        times=np.unique(np.r_[np.arange(a,b,6),b-1]);results=[]
        for f in times:
            g=np.asarray(attr.Get(int(z['source_frame'][f])+1))
            results.append(solve_frame(G[f],sk,s,objtree(g,tri),g,tri,edges,labels,options['vertices'],options['jaw']['digit'],table))
        samples=np.stack([q[1] for q in results]);params=gaussian_filter1d(np.stack([np.interp(fr,times,col) for col in samples.T],axis=1),1.4,axis=0)
        mix=ease((fr-a+16)/16)*ease((b+15-fr)/16)
        for i,o in enumerate(windows):
            if j!=i and o['side']==e['side']:mix[o['begin']:o['end']]=0
        params*=mix[:,None];r=R.from_rotvec(params[:,3:6]).as_matrix();ref=W.copy();ref[:,:3,3]+=params[:,:3];ref[:,:3,:3]=r@W[:,:3,:3];realize(x,G,s,ref)
        for i,d in enumerate(DIGITS):
            h=names.index(s+'_'+d+'1');p=prior['parents'][h];Q=G[:,p,:3,:3]
            x[:,h,:3,:3]=Q.transpose(0,2,1)@R.from_rotvec(params[:,6+3*i:9+3*i]).as_matrix()@Q@x[:,h,:3,:3]
        summary.append(dict(event=j,frames=times.tolist(),params=samples.tolist(),crossing_edges_at_knots=[q[2] for q in results]));print(k,j,'knots',len(times),flush=True)
    out=folder/variant/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));cfg.update(parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),sheet_projection=summary);(out/'config.json').write_text(json.dumps(cfg))
    specs[k]['windows']=windows
    try:
        os.environ['A1_CLOTH_VARIANT']=variant;verify_full(k,windows);evaluate(k,variant);assess((variant,k));print(k,summarize(k,variant)['geometry_reasons'],flush=True)
    finally:specs[k]['windows']=orig
    cloth_witness.audit(k);cloth_relative.audit(k)
def perform(k):
    try:fit_task(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(perform,[k for k in plan if k.startswith('fold_')]))

"""Keep the two opposed finger pads at a sewn edge while moving the rest of the hand around the full folded sheet."""
from cloth_contact_project import *
from scipy.spatial.transform import Slerp
VERSION='overnight_cloth_orbit'
def fit(k,accessible=False,local=False):
    variant='overnight_accessible_orbit' if accessible else VERSION
    parent='overnight_accessible_projection' if accessible else 'overnight_sheet_projection'
    if local:
        parent,variant='overnight_accessible_orbit','overnight_local_seam'
        witness=read(HERE/'cloth_witness'/parent/(k+'.json'))
    src=worker_path(k,parent);z=dict(np.load(src));cfg=read(src.with_name('config.json'));x=z['local'].copy();windows=cfg['selected_windows'];orig=specs[k]['windows']
    stage=Usd.Stage.Open(read(Path(specs[k]['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));attr=me.GetPointsAttr();tri=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);C=np.asarray(tables[k]['corners']);top=np.median(C[:,2]);eq=ConvexHull(C[:,:2]).equations;fr=np.arange(len(x));logs=[]
    for j,e in enumerate(windows):
        ev=cfg['events'][j]
        if not ev.get('vertices'):continue
        aa,bb=e['begin'],e['end'];s=e['side'][0].upper();w=names.index(s+'_Hand');sh=names.index(s+'_Upperarm');el=names.index(s+'_Forearm');sk=skins[s];G=fk(x,prior['parents'],z['world_transform']);W=G[:,w]
        times=np.unique(np.r_[np.arange(aa,bb,5),bb-1]);tr=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(tr[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        # Evaluate a coarse mesh here. The final witness queries every edge on every original frame.
        sub=edges[::3];tips=[sk.tip[i] for i in (0,ev['jaw']['digit'])];angles=np.array([[spin,bend,dist] for spin in (-90,-55,-28,0,28,55,90) for bend in (-36,-18,0,18,36) for dist in (0,.0028)])
        if local:
            failures=[m['frame'] for m in witness['events'][j]]
            if not failures:continue
            # Add knots before and after each observed failure, including identity boundary knots.
            dist=np.min(np.abs(fr[:,None]-np.asarray(failures)),axis=1)
            times=np.unique(np.r_[aa,fr[(fr>=aa)&(fr<bb)&(dist<=6)],bb-1]);sub=edges
            angles=np.array([[spin,bend,dist] for spin in (-25,-12,0,12,25) for bend in (-14,-7,0,7,14) for dist in (-.0018,0,.0024)])
        # Smoothness penalizes both rapid changes of approach direction and tangential pad slip.
        step=angles[:,None,:]-angles[None,:,:];smooth=.0032*(step[:,:,0]**2+step[:,:,1]**2)+1.5e6*step[:,:,2]**2
        matrices=[];origins=[];costs=[];surfaces=[];frames=[]
        for f in times:
            cloth=np.asarray(attr.Get(int(z['source_frame'][f])+1));target=cloth[ev['vertices']].mean(0);tree=objtree(cloth,tri);P=sk.points(G[f])*.001
            pq=np.stack([P[ix[np.argmin(np.linalg.norm(P[ix]-target,axis=1))]] for ix in tips]);pin=pq.mean(0);ax=unit(pq[0]-pq[1]);toward=unit(W[f,:3,3]-pin);out=unit(toward-ax*(toward@ax));bending=unit(np.cross(ax,out))
            if np.linalg.norm(bending)<.95:raise ValueError('unstable jaw axis')
            rots=R.from_rotvec(angles[:,0,None]*np.pi/180*ax).as_matrix()@R.from_rotvec(angles[:,1,None]*np.pi/180*bending).as_matrix()
            offsets=(rots@out[:,None])[:,:,0]*angles[:,2,None];candidate=(P-pin)@rots.transpose(0,2,1)+pin+offsets[:,None];take=sub
            # Shoot native edge segments in one call, across every candidate for the same garment frame.
            steps=candidate[:,take[:,1]]-candidate[:,take[:,0]];rays=np.concatenate([candidate[:,take[:,0]],steps],2);hit=tree.cast_rays(tensor(rays.reshape(-1,6)),nthreads=2)['t_hit'].numpy().reshape(steps.shape[:2]);depth=np.maximum(0,np.minimum(hit,1-hit))*np.linalg.norm(steps,axis=2)
            below=np.minimum(-(candidate[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),top-candidate[:,:,2]).max(1)
            contact=[]
            for ids in tips:
                ans=tree.compute_closest_points(tensor(candidate[:,ids].reshape(-1,3)),nthreads=1)['points'].numpy().reshape(len(angles),len(ids),3)
                gap=np.linalg.norm(candidate[:,ids]-ans,axis=2);contact.append(np.partition(gap,2,axis=1)[:,2]); 
            miss=np.max(contact,axis=0);centers=(rots@(W[f,:3,3]-pin)[:,None])[:,:,0]+pin+offsets
            span=np.linalg.norm(G[f,sh,:3,3]-G[f,el,:3,3])+np.linalg.norm(G[f,el,:3,3]-W[f,:3,3]);reach=np.linalg.norm(centers-G[f,sh,:3,3],axis=1)
            cost=6*(depth>.00065).sum(1)+12*depth.max(1)*1000+2e5*depth.sum(1)+26*np.maximum(0,below*1000-.4)**2+35*np.maximum(0,miss*1000-2.7)**2+6*np.maximum(0,(reach-span)*1000)**2+.0015*(angles[:,:2]**2).sum(1)
            if local:
                cost += 20000*(np.any(angles!=0,axis=1))*(dist[f]>=6)
            matrices.append(rots);origins.append(centers);surfaces.append(np.stack(contact));costs.append(cost)
        previous=costs[0];back=[]
        for cost in costs[1:]:
            stage_cost=previous[:,None]+smooth;ix=stage_cost.argmin(0);previous=stage_cost[ix,np.arange(len(ix))]+cost;back.append(ix)
        path=[int(previous.argmin())]
        for prev in back[::-1]:path.append(int(prev[path[-1]]))
        path=path[::-1];Q=np.stack([m[h] for m,h in zip(matrices,path)]);t=np.stack([c[h] for c,h in zip(origins,path)])-W[times,:3,3];rot=Slerp(times,R.from_matrix(Q))(np.clip(fr,aa,bb-1));mix=ease((fr-aa+18)/18)*ease((bb+17-fr)/18)
        if local:mix*=np.clip((7-dist)/3,0,1)
        for h,o in enumerate(windows):
            if h!=j and o['side']==e['side']:mix[o['begin']:o['end']]=0
        shift=np.column_stack([np.interp(fr,times,c) for c in t.T]);goal=W.copy();goal[:,:3,3]+=shift*mix[:,None];goal[:,:3,:3]=R.from_rotvec(rot.as_rotvec()*mix[:,None]).as_matrix()@W[:,:3,:3];realize(x,G,s,goal)
        logs.append(dict(event=j,knots=times.tolist(),orbit=angles[path].tolist(),active_digit=ev['jaw']['digit'],edge=ev['vertices']));print(k,j,len(times),flush=True)
    dest=folder/variant/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));cfg.update(parent=parent,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),orbits=logs);(dest/'config.json').write_text(json.dumps(cfg));specs[k]['windows']=windows
    try:
        os.environ['A1_CLOTH_VARIANT']=variant;verify_full(k,windows);evaluate(k,variant);assess((variant,k));print(k,summarize(k,variant)['geometry_reasons'],flush=True)
    finally:specs[k]['windows']=orig
    cloth_witness.audit(k);cloth_relative.audit(k)
def safe(k):
    try:fit(k)
    except Exception:print(k,traceback.format_exc(),flush=True)

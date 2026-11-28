"""Oppose two native fingertips across a moving cloth hem, with the palm outside the garment."""
from inspect_motion import HERE,plan,evaluate
import sys
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from templates import *
from cloth_material import choose_hem,verify_full
from qualification import summarize
from patchaudit import assess
from patchaudit import patches
from scipy.spatial.distance import cdist
import os
VARIANT=os.environ.get('A1_CLOTH_VARIANT','overnight_hem')
def basis(n,side):
    normal=unit(n);h=unit(side-(side*normal).sum(-1,keepdims=True)*normal)
    return np.stack([h,np.cross(normal,h),normal],-1)

def solve(k):
    row=specs[k];vs=[v for v in ('locked','sequence','trajectory','axial','bridge') if (folder/v/(k+'.json')).exists()]
    v=min(vs,key=lambda q:rate(k,q)+1000*int(any(read(folder/q/(k+'.json'))['cross'].values())))
    base=folder/v/k;z=dict(np.load(base/'worker.npz'));x=z['local'].copy();geo=Geometry(run,dict(row['input'],key=k));n=len(x);fr=np.arange(n)
    stage=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source']);mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);resolved=[dict(e) for e in row['windows']]
    es,counts=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0,return_counts=True)
    edges=es[counts==1];attr=mesh.GetPointsAttr();rec=[]
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper();sk=skins[s];wr=names.index(s+'_Hand');js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));target=target_for(geo,e,z);f=(a+b)//2
        start=np.asarray(attr.Get(int(z['source_frame'][a])+1));vtx=e['vertex'];pool=edges
        # Solid cloth assets have two skins and a stitched perimeter. Locate the
        # seam where horizontal exterior faces meet the material's narrow wall.
        normal=unit(np.cross(start[faces[:,1]]-start[faces[:,0]],start[faces[:,2]]-start[faces[:,0]]))
        if not len(pool):
            eid={tuple(edge):i for i,edge in enumerate(es)};adj=[[] for edge in es]
            for i,tri0 in enumerate(faces):
                for l,h in ((0,1),(1,2),(2,0)):adj[eid[tuple(sorted((tri0[l],tri0[h]))) ]].append(i)
            ids=[i for i,group in enumerate(adj) if len(group)==2 and np.abs(normal[group,2]).max()>.65 and abs(normal[group[0]]@normal[group[1]])<.72]
            pool=es[ids]
        if not len(pool):continue
        edge,selection=choose_hem(k,j,stage,faces,es,pool,z)
        e=resolved[j];e['vertex']=int(edge[0]);target=target_for(geo,e,z)
        adjacent=np.flatnonzero(np.isin(faces,edge).sum(1)==2);tri=faces[adjacent[np.abs(normal[adjacent,2]).argmax()]];opp=next(t for t in tri if t not in edge)
        pos=np.stack([np.asarray(attr.Get(int(z['source_frame'][i])+1))[np.r_[edge,opp]] for i in range(a,b)])
        u=pos[:,1]-pos[:,0];mid=pos[:,:2].mean(1);outside=mid-pos[:,2];N=unit(np.cross(u,outside));T=np.tile(np.eye(4),(n,1,1));T[a:b,:3,:3]=basis(N,outside);T[a:b,:3,3]=mid
        g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr];templates=list(library(s))
        for source in vs:
            zz=np.load(folder/source/k/'worker.npz');gg=fk(zz['local'],prior['parents'],zz['world_transform'])
            for i in np.linspace(a,b-1,9).astype(int):
                P=sk.points(gg[i]);w=gg[i,wr]
                if crossings(P,sk,gg[i],s):continue
                templates.append((source+str(i),(P-w[:3,3]*1000)@w[:3,:3],zz['local'][i,js,:3,:3]))
        options=[];cs=np.array(tables[k]['corners']);eq=ConvexHull(cs[:,:2]).equations
        for label,P,rotation in templates:
            for digit in (1,2):
                A=P[sk.tip[0]];B=P[sk.tip[digit]];dist=cdist(A,B);ii,jj=np.unravel_index(dist.argmin(),dist.shape)
                if dist[ii,jj]>13:continue
                pinch=(A[ii]+B[jj])*.5;src=basis(A[ii]-B[jj],-pinch)
                for sign in (1,-1):
                    for tilt in ((-70,-42,-18,0,18,42,70) if VARIANT=='overnight_crease' else (0,-18,18)):
                        orient=R.from_rotvec(np.array([0,1.,0])*np.deg2rad(tilt)).as_matrix()@np.diag([1,sign,sign])@src.T
                        wu=P@orient.T;ctr=pinch@orient.T
                        for inward in (1.5,4.0,7.0):
                            off=np.array([-inward,0.,0.])-ctr
                            pp=wu+off
                            # For a planar part of the hem, only the tips may wrap past its edge.
                            pthumb=pp[sk.digit[0]]
                            others=np.concatenate([pp[ix] for ix in sk.digit[1:]])
                            depth1=np.maximum(0,-sign*pthumb[:,2]);depth2=np.maximum(0,sign*others[:,2])
                            cost=(np.minimum(np.maximum(0,-pthumb[:,0]),depth1).max()**2+np.minimum(np.maximum(0,-others[:,0]),depth2).max()**2)
                            sf=np.unique(np.linspace(a,b-1,12).astype(int));V=(pp[None,::9]*.001)@T[sf,:3,:3].transpose(0,2,1)+T[sf,None,:3,3]
                            under=np.minimum(-(V[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(cs[:,2])-V[:,:,2]).max()*1000
                            desired=T[sf,:3,:3]@(off*.001)+T[sf,:3,3];travel=np.linalg.norm(desired-W[sf,:3,3],axis=1).max()
                            cost+=28*max(0,under-.8)**2+5*max(0,dist[ii,jj]-3)**2+22*travel
                            options.append((cost,label,rotation,orient,off,P))
        winner=None
        sample=np.unique(np.linspace(a,b-1,9).astype(int))
        cloth_frames={i:objtree(np.asarray(attr.Get(int(z['source_frame'][i])+1)),faces) for i in sample} if VARIANT=='overnight_crease' else {}
        patches_by_frame={i:target(i) for i in sample}
        fs=np.concatenate(sk.faces)
        hand_edges=np.unique(np.sort(np.r_[fs[:,[0,1]],fs[:,[0,2]],fs[:,[1,2]]],axis=1),axis=0)
        for cost,label,rot,Q,t,P in sorted(options,key=lambda q:q[0])[:(90 if cloth_frames else 36)]:
            hard=0
            for i in sample:
                pp=(P@Q.T+t)@T[i,:3,:3].T+T[i,:3,3]*1000;tree,M=patches_by_frame[i]
                if not patches(pp,sk,tree,M,True):hard+=1
                if cloth_frames:
                    skin=pp*.001;scene=cloth_frames[i];near=scene.compute_distance(tensor(skin),nthreads=1).numpy()
                    ed=hand_edges[near[hand_edges].min(1)<.012]
                    if len(ed) and raycross(scene,skin,ed)>=3:hard+=5
            sc=cost+hard*250
            if winner is None or sc<winner[0]:winner=(sc,label,rot,Q,t)
        if not winner:continue
        sc,label,rot,Q,t=winner;rel=np.eye(4);rel[:3,:3]=Q;rel[:3,3]=t*.001
        dest=T@rel;delta=np.linalg.inv(W)@dest;delta[:a]=delta[a];delta[b:]=delta[b-1];weight=ease((fr-a+25)/25)*ease((b+24-fr)/25)
        for l,peer in enumerate(row['windows']):
            if j!=l and peer['side']==e['side']:weight[peer.get('start',peer.get('begin')):peer.get('end_exclusive',peer.get('end'))]=0
        out=W.copy();out[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*weight[:,None]).as_matrix();out[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*weight[:,None])[:,:,None])[:,:,0]
        realize(x,g,s,out);fingers(x,js,rot,weight);rec.append(dict(side=s,event=j,edge=edge.tolist(),selection=selection,triangle=tri.tolist(),relative=rel.tolist(),template=label,score=float(sc)))
    for s in 'LR':
        sk=skins[s];idx=[names.index(s+'_'+digit+str(i)) for digit in DIGITS for i in (1,2,3)]
        held=np.zeros(n,bool)
        for e in resolved:
            if e['side'][0].upper()==s:held[e['begin']:e['end']]=True
        for nstep in range(4):
            gg=fk(x,prior['parents'],z['world_transform']);bad=np.array([bool(crossings(sk.points(H),sk,H,s)) for H in gg])&~held
            if not bad.any():break
            from scipy.ndimage import maximum_filter1d,gaussian_filter1d
            w=np.maximum(bad.astype(float),gaussian_filter1d(maximum_filter1d(bad.astype(float),7),1.7))*~held
            fingers(x,idx,prior['rest'][idx,:3,:3],.3*w)
    out=folder/VARIANT/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    cfg=dict(parent=v,events=rec,selected_windows=resolved,solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(cfg))
    original=row['windows'];row['windows']=resolved
    try:
        evaluate(k,VARIANT);assess((VARIANT,k));full=verify_full(k,resolved);quality=summarize(k,VARIANT)
        print(k,quality['geometry_reasons'],full,flush=True)
    finally:row['windows']=original
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(solve,['fold_short_shirts','fold_short_pants','fold_towels']))

"""Choose a sequence of native pinches on the measured moving cloth, with the full garment as a collider."""
from qualification import *
from cloth_frame import patch_frames
from patchaudit import patches
from lock import realize,fingers,ease,R
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from concurrent.futures import ProcessPoolExecutor
V='overnight_cloth_follow'
def solve(k):
    row=specs[k];base='overnight_free_reach';z=dict(np.load(worker_path(k,base)));x=z['local'].copy();geo=Geometry(run,dict(row['input'],key=k))
    stage=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));att=me.GetPointsAttr();faces=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    corners=np.array(tables[k]['corners']);eq=ConvexHull(corners[:,:2]).equations;level=np.median(corners[:,2]);fr=np.arange(len(x));configs=[]
    vs=[v for v in (base,'overnight_finger_space','overnight_finger_track','overnight_hem','overnight_crease',plan[k]['variant']) if worker_path(k,v).exists()]
    bank={}
    for v in dict.fromkeys(vs):
        src=np.load(worker_path(k,v));bank[v]=(src['local'],fk(src['local'],prior['parents'],z['world_transform']))
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper();a,b=e['begin'],e['end'];w=names.index(s+'_Hand');sk=skins[s];js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)];T,ring=patch_frames(me,e['vertex'],z['source_frame'],a)
        seed=np.unique(np.linspace(a,b-1,13,dtype=int));sample=np.unique(np.r_[np.arange(a,b,7),b-1]);target=target_for(geo,e,z);gg=fk(x,prior['parents'],z['world_transform']);fs=np.concatenate(sk.faces);edges=np.unique(np.sort(np.r_[fs[:,[0,1]],fs[:,[1,2]],fs[:,[0,2]]],axis=1),axis=0)
        options=[]
        for label,(loc,G) in bank.items():
            for f in seed:
                P=sk.points(G[f]);surface,inv=target(f)
                if crossings(P,sk,G[f],s):continue
                if not patches(P,sk,surface,inv,True):continue
                local=(P*.001-T[f,:3,3])@T[f,:3,:3];pose=np.linalg.solve(T[f],G[f,w]);options.append((label,int(f),local,pose,loc[f,js,:3,:3]))
        if not options:configs.append(dict(event=j,reason='no noncrossing native pinch on this material patch'));continue
        C=[];w0=gg[:,w];sample_data=[]
        for t in sample:
            coords=np.asarray(att.Get(int(z['source_frame'][t])+1));full=objtree(coords,faces);tar,iv=target(t);cost=[]
            for label,f,local,pose,rot in options:
                P=local@T[t,:3,:3].T+T[t,:3,3];active=patches(P*1000,sk,tar,iv,True)
                near=full.compute_distance(tensor(P),nthreads=1).numpy();ee=edges[near[edges].min(1)<.012];cross=raycross(full,P,ee) if len(ee) else 0
                intr=np.minimum(-(P[:,:2]@eq[:,:2].T+eq[:,2]).max(1),level-P[:,2]).max()*1000
                W=T[t]@pose;rw=np.linalg.norm(W[:3,3]-w0[t,:3,3]);cost.append(150*int(not active)+22*min(cross,12)+8*max(0,intr-1.7)**2+18*rw)
            C.append(cost)
        c=np.array(C);cent=np.stack([o[3][:3,3] for o in options]);ori=np.stack([o[3][:3,:3] for o in options]);states=len(cent);rotcost=np.linalg.norm(ori[:,None]-ori[None],axis=(2,3))
        P=.028*np.sum(((cent[:,None]-cent[None])*1000)**2,axis=2)+24*rotcost**2;prev=c[0];ptr=[]
        for t in c[1:]:
            score=prev[:,None]+P;i=score.argmin(0);prev=score[i,np.arange(states)]+t;ptr.append(i)
        choices=[prev.argmin()]
        for link in ptr[::-1]:choices.append(link[choices[-1]])
        select=np.array(choices[::-1]);times=np.clip(fr,sample[0],sample[-1]);i=np.minimum(np.searchsorted(sample,times,side='right')-1,len(sample)-2);frac=ease((times-sample[i])/(sample[i+1]-sample[i]));ids=select[i];jd=select[i+1]
        def mix(Q,A,B,coeff):
            return Q[A]@R.from_rotvec(R.from_matrix(Q[A].transpose(0,2,1)@Q[B]).as_rotvec()*coeff[:,None]).as_matrix()
        dest=w0.copy();tarW=T.copy();tarW[:,:3,:3]=T[:,:3,:3]@mix(ori,ids,jd,frac);tarW[:,:3,3]+=(T[:,:3,:3]@(cent[ids]*(1-frac[:,None])+cent[jd]*frac[:,None])[:,:,None])[:,:,0]
        mask=ease((fr-a+18)/18)*ease((b+17-fr)/18)
        for o in row['windows']:
            if o!=e and o['side']==e['side']:mask[o['begin']:o['end']]=0
        D=np.linalg.solve(w0,tarW);D[:a]=D[a];D[b:]=D[b-1];dest[:,:3,:3]=w0[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*mask[:,None]).as_matrix()
        dest[:,:3,3]+=(w0[:,:3,:3]@(D[:,:3,3]*mask[:,None])[:,:,None])[:,:,0];realize(x,gg,s,dest)
        rot=np.stack([o[4] for o in options]);rotations=np.stack([mix(rot[:,d],ids,jd,frac) for d in range(len(js))],axis=1);fingers(x,js,rotations,mask)
        configs.append(dict(event=j,vertex=e['vertex'],ring=ring.tolist(),sample=sample.tolist(),sequence=[[options[h][0],options[h][1]] for h in select],score=float(prev.min())))
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=base,parent_sha256=sha(worker_path(k,base)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),events=configs)))
    import os
    from cloth_material import verify_full
    os.environ['A1_CLOTH_VARIANT']=V;full=verify_full(k,row['windows']);evaluate(k,V);assess((V,k));print(k,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.cloth-follow-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,[k for k in plan if k.startswith('fold_')]))

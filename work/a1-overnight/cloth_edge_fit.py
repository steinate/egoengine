"""Fit a near-tangent pinch from the free side of a co-moving material edge and verify the complete cloth."""
from cloth_follow import *
from hem_fit import basis
from templates import library
from scipy.stats import qmc
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from cloth_material import verify_full
import os
V='overnight_cloth_edge_fit'
def choices(k,s,sk,z,base,wr,js,e):
    templates=list(library(s));aa,bb=e['begin'],e['end'];bank={}
    for v in (base,'overnight_cloth_digits','overnight_hem','overnight_crease'):
        if not worker_path(k,v).is_file():continue
        zz=np.load(worker_path(k,v));samples=np.linspace(aa,bb-1,3).astype(int)
        for i,g in zip(samples,fk(zz['local'][samples],prior['parents'],zz['world_transform'])):
            pp=sk.points(g)
            if crossings(pp,sk,g,s):continue
            templates.append((v+str(i),(pp-g[wr,:3,3]*1000)@g[wr,:3,:3],zz['local'][i,js,:3,:3]))
    samples=qmc.Sobol(4,scramble=True,seed=827).random_base2(7)
    for i,(name,_,init) in enumerate(templates):
        y=np.repeat(z['local'][aa:aa+1],len(samples),axis=0);y[:,js,:3,:3]=init
        par=(samples*2-1)*np.deg2rad([8,13,14,7]);par[0]=0
        for j in range(5):
            dr=np.zeros((len(y),3,3));dr[:,0,0]=par[:,3]*(1 if j<2 else -.35)
            dr[:,:,2]=(-1 if s=='L' else 1)*par[:,min(j,2),None]*[.65,1.,.8]
            y[:,js[3*j:3*j+3],:3,:3]=y[:,js[3*j:3*j+3],:3,:3]@R.from_rotvec(dr.reshape(-1,3)).as_matrix().reshape(len(y),3,3,3)
        gs=fk(y,prior['parents'],z['world_transform'])
        for l,g in enumerate(gs):
            pp=sk.points(g);p=(pp-g[wr,:3,3]*1000)@g[wr,:3,:3];A=p[sk.tip[0]]
            for digit in [1,2]:
                B=p[sk.tip[digit]];dist=cdist(A,B);ia,ib=np.unravel_index(dist.argmin(),dist.shape);gap=dist[ia,ib]
                if not 1.8<=gap<=6.0:continue
                m=(A[ia]+B[ib])*.5;normal=unit(A[ia]-B[ib]);side=unit(m-normal*(m@normal))
                for spin in (0,-.63,.63):
                    side1=R.from_rotvec(spin*normal).apply(side);F=basis(normal,side1);P=(p-m)@F
                    # At 2.5 mm of engagement only the tips extend past the fabric's free edge.
                    beyond=P[:,0]>-2.5
                    cloth=np.maximum(0,1.8-abs(P[:,2]))*beyond
                    # Paired pads must graze a single layer at distinct surfaces.
                    cap=max(0,-np.percentile(P[sk.tip[0],2],4))+max(0,np.percentile(P[sk.tip[digit],2],96))
                    cost=cloth.sum()*.75+cloth.max()*3+.30*cap+.7*abs(gap-3.6)
                    bucket=(digit,int(gap),int(spin*2),name)
                    if bucket in bank and bank[bucket][0]<=cost:continue
                    if crossings(pp,sk,g,s):continue
                    other=[p[u].mean(0) for u in sk.tip[1:]]
                    axis=unit((g[names.index(s+'_Pinky1'),:3,3]-g[names.index(s+'_Index1'),:3,3])@g[wr,:3,:3])
                    if min(np.diff(other,axis=0)@axis)<-1:continue
                    bank[bucket]=(cost,P*.001,F,m*.001,y[l,js,:3,:3].copy(),dict(template=name,actuator_rad=par[l].tolist(),digit=digit,delta_mm=float(gap),spin=spin))
    return sorted(bank.values(),key=lambda u:u[0])[:32]
def fit(k,crease=False,accessible=False):
    variant='overnight_accessible_hem' if accessible else 'overnight_cloth_folds' if crease else V
    parent='overnight_cloth_digits';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();n=len(x);fr=np.arange(n);orig=specs[k]['windows'];res=[dict(e) for e in orig];geo=Geometry(run,dict(specs[k]['input'],key=k));stage=Usd.Stage.Open(read(Path(specs[k]['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));attr=me.GetPointsAttr();tri=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);srcframes=z['source_frame'];cloth=np.stack([np.asarray(attr.Get(int(frame)+1)) for frame in srcframes]);ee,counts=np.unique(np.sort(tri[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0,return_counts=True);cs=np.array(tables[k]['corners']);eq=ConvexHull(cs[:,:2]).equations;top=np.median(cs[:,2]);log=[]
    for j,e in enumerate(orig):
        a,b=e['begin'],e['end'];s=e['side'][0].upper();wr=names.index(s+'_Hand');sk=skins[s];js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)];y=cloth[a];G=fk(x,prior['parents'],z['world_transform']);W=G[:,wr];point=int(e['vertex']);faces=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];hand_edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        bank=choices(k,s,sk,z,parent,wr,js,e)
        if not bank:log.append(dict(event=j,reason='No admissible opposed digit shape'));continue
        fs=np.unique(np.r_[a,np.linspace(a,b-1,11,dtype=int),b-1]);trees={f:objtree(cloth[f],tri) for f in fs};edge=ee[counts==1]
        if crease:
            # A hem can be sewn shut. Include high-dihedral seams and silhouette folds on the actual material.
            indexed=np.sort(tri[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1);seg,rev=np.unique(indexed,axis=0,return_inverse=True)
            norm=unit(np.cross(y[tri[:,1]]-y[tri[:,0]],y[tri[:,2]]-y[tri[:,0]]))
            mapping=np.argsort(rev,kind='stable');co=np.bincount(rev);starts=np.cumsum(np.r_[0,co[:-1]]);pair=np.flatnonzero(co==2)
            face1=mapping[starts[pair]]//3;face2=mapping[starts[pair]+1]//3
            folded=(norm[face1]*norm[face2]).sum(1)<.63
            seam=seg[pair[folded]]
            edge=np.unique(np.r_[edge,seam],axis=0)
        if not len(edge):
            normals=unit(np.cross(y[tri[:,1]]-y[tri[:,0]],y[tri[:,2]]-y[tri[:,0]]));flat=tri[abs(normals[:,2])>.72];walls=tri[abs(normals[:,2])<.57]
            eflat=set(map(tuple,np.sort(flat[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)));ewall=set(map(tuple,np.sort(walls[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)));edge=np.array(sorted(eflat&ewall))
        if not len(edge):log.append(dict(event=j,reason='no traceable sewn or open hem'));continue
        edmean=cloth[fs][:,edge].mean(2);rel=edmean-cloth[fs,point,None];dist=np.linalg.norm(rel,axis=2).max(0);drift=np.linalg.norm(rel-rel[0],axis=2).max(0);height=edmean[0,:,2]-top
        if crease:
            patch_motion,_=patch_frames(me,point,srcframes,a);co_moving=np.einsum('tni,tij->tnj',rel,patch_motion[fs,:3,:3])
            drift=np.linalg.norm(co_moving-co_moving[0],axis=2).max(0)
        possible=np.flatnonzero((dist<(.155 if accessible else .11 if crease else .093))&(drift<(.045 if crease else .035)))
        if not len(possible):log.append(dict(event=j,reason='no nearby edge remained on moving panel'));continue
        order=possible[np.argsort((.6*dist+1.5*drift-.35*np.clip(height,-.01,.030))[possible])];selected=[]
        for h in order:
            if any(np.linalg.norm(edmean[0,h]-edmean[0,i])<.008 for i in selected):continue
            selected.append(h)
            if len(selected)==9:break
        if accessible:
            from hem_clearance import rank_sites
            hz=np.unique(np.linspace(a,b-1,min(33,b-a),dtype=int))
            selected=rank_sites(cloth,tri,edge,possible,hz,top,eq,.6*dist+1.5*drift)
        candidates=[]
        for h in selected:
            edgeid=edge[h];adj=tri[np.isin(tri,edgeid).sum(1)==2];norm=unit(np.cross(y[adj[:,1]]-y[adj[:,0]],y[adj[:,2]]-y[adj[:,0]]));third=next(int(i) for i in adj[np.argmax(abs(norm[:,2]))] if i not in edgeid)
            d0,d1=edgeid;origin=(y[d0]+y[d1])*.5;inward=unit(y[third]-origin);line=unit(y[d1]-y[d0]);inward=unit(inward-line*(line@inward));normal=unit(np.cross(line,inward));T,ring=patch_frames(me,int(d0),srcframes,a);T[:,:3,3]=cloth[:,edgeid].mean(1)
            origF=basis(normal,inward);tarE=dict(e,vertex=int(d0));tar=target_for(geo,tarE,z);cache={}
            for fi in fs:cache[fi]=tar(fi)
            scores=[]
            for opt in bank:
                _,local,F,mid,frot,info=opt
                for flip in (1.,-1.):
                    for tilt in (-.42,-.20,0.,.20,.42):
                        F0=origF@R.from_rotvec([0.,tilt,0.]).as_matrix()@np.diag([1.,flip,flip])
                        for depth in (-.0008,.0015,.0035):
                            P=local@F0.T+origin+inward*depth;sc=trees[a];gap=sc.compute_distance(tensor(P[np.concatenate(sk.tip)]),nthreads=1).numpy()
                            dpad=np.split(gap,np.cumsum([len(ix) for ix in sk.tip])[:-1]);ds=[np.sort(pad)[2] for pad in dpad]
                            if max(ds[0],ds[info['digit']])>.0042:continue
                            under=np.minimum(-(P[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-P[:,2]).max()*1000
                            hits=sc.cast_rays(tensor(np.c_[P[hand_edges[:,0]],P[hand_edges[:,1]]-P[hand_edges[:,0]]]),nthreads=1)['t_hit'].numpy()
                            cross=int(((hits>.055)&(hits<.945)).sum());value=5*cross+22*max(0,under-1.)+1000*max(ds[0],ds[info['digit']])
                            scores.append((value,F0,depth,opt))
            for _,F0,depth,opt in sorted(scores,key=lambda item:item[0])[:10]:
                _,local,F,mid,frot,info=opt;baseP=local@F0.T+inward*depth;orient=F0@F.T;trans=inward*depth-orient@mid
                worst=bad=deep=0;miss=0;travel=0.
                for fi in fs:
                    p=baseP@T[fi,:3,:3].T+T[fi,:3,3];ed=hand_edges;step=p[ed[:,1]]-p[ed[:,0]];h0=trees[fi].cast_rays(tensor(np.c_[p[ed[:,0]],step]),nthreads=1)['t_hit'].numpy();cross=((np.minimum(h0,1-h0)*np.linalg.norm(step,axis=1))>.00065).sum();worst=max(worst,cross);bad+=cross>=3;miss+=int(not patches(p*1000,sk,*cache[fi],True))
                    intr=np.minimum(-(p[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-p[:,2]).max()*1000;deep=max(deep,intr);travel=max(travel,np.linalg.norm(T[fi,:3,:3]@trans+T[fi,:3,3]-W[fi,:3,3]))
                value=bad*35+min(worst,100)*3+100*miss+25*max(0,deep-1.8)**2+12*travel
                candidates.append((value,T,trans,orient,frot,tarE,dict(event=j,vertices=edgeid.tolist(),original_vertex=point,drift_mm=float(drift[h]*1000),max_distance_mm=float(dist[h]*1000),jaw=info,material_wrist_translation=trans.tolist(),material_wrist_rotation=orient.tolist(),deep_mm=float(deep),missed=int(miss),crossed=int(bad),maximum_crossed_edges=int(worst))))
        if not candidates:log.append(dict(event=j,reason='no reachable candidate at the material edge'));continue
        v,T,tr,rot,frot,target,notes=min(candidates,key=lambda item:item[0]);res[j]=target;log.append(notes);print(k,j,len(candidates),notes,flush=True)
        goal=T.copy();goal[:,:3,:3]=T[:,:3,:3]@rot;goal[:,:3,3]+=T[:,:3,:3]@tr;mix=ease((fr-a+24)/24)*ease((b+23-fr)/24)
        for i,other in enumerate(orig):
            if i!=j and other['side']==e['side']:mix[other['begin']:other['end']]=0
        d=np.linalg.solve(W,goal);d[:a]=d[a];d[b:]=d[b-1];des=W.copy();des[:,:3,3]+=(W[:,:3,:3]@(d[:,:3,3]*mix[:,None])[:,:,None])[:,:,0];des[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(d[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();realize(x,G,s,des);fingers(x,js,frot,mix)
    dest=folder/variant/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));(dest/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),events=log,selected_windows=res)))
    specs[k]['windows']=res
    try:
        os.environ['A1_CLOTH_VARIANT']=variant;verify_full(k,res);evaluate(k,variant);assess((variant,k));print(k,summarize(k,variant)['geometry_reasons'],flush=True)
    finally:specs[k]['windows']=orig
def safe(k):
    try:fit(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(safe,[k for k in plan if k.startswith('fold_')]))

"""Reorient the fitted hand around its native wrist to put two pads on the recorded object."""
from surface_fit import *
def optimize(k,source,number,arm=False):
    parent=root/'final'/k if not arm else reg/k
    src=root/('candidates' if arm else 'digit-fits')/str(source)/k
    dst=root/('candidates' if arm else 'digit-fits')/str(number)/k
    d=dict(np.load(src/'worker.npz'));ref=dict(np.load(parent/'worker.npz'))
    cfg=read(reg/k/'config.json');m=dict(cfg['views'][cfg['default_view']]['input'],key=k);geom=Geometry(run,m)
    G,H=[h.fk(t['local'],t['world_transform']) for t in (d,ref)]
    S=dict(L=np.load(run/'a1-joint-replan/skin-L.npz'),R=np.load(run/'a1-joint-replan/skin-R.npz'));tbl=table(m);receipts=[]
    raw=number==79
    for ev,event in zip(cfg['interaction_windows'],read(src/'grasp.json')['events']):
        if event['two_p95_mm']<8 and k not in ('store_the_toothbrushes_part2','sort_the_rubbish_1l1r','flip_the_package_on_conveyor'):continue
        tree,T=surface(geom,ev)
        if tree is None:continue
        side=event['side'];b,z=event['begin'],event['end'];knots=np.unique(np.r_[np.arange(b,z,4),z-1]);N=len(knots);row=np.arange(N)
        j=h.idx(side+'_Hand');c=h.idx(side+'_Clavicle')
        center=G[knots,j,:3,3];inv=T[knots];oldshift=G[knots,c,:3,3]-H[knots,c,:3,3]
        if arm:oldshift*=0
        ids=[];groups=[]
        for i,f in enumerate(('Thumb','Index','Mid','Ring','Pinky')):
            for p in (1,2,3):
                members=np.flatnonzero(S[side]['dom']==h.idx(side+'_'+f+str(p)))
                start=len(ids);ids.extend(members)
                if p==3 and i<2:groups.append(np.arange(start,len(ids)))
        X=skin_points(run,side,G[knots],ids)-center[:,None];q=np.zeros((N,6))
        def pts(q):return X@R.from_rotvec(q[:,3:]).as_matrix().transpose(0,2,1)+center[:,None]+q[:,None,:3]/1000
        def table_sd(v):
            eq,top=tbl
            return np.maximum((v[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),v[:,:,2]-top)
        floor=np.minimum(0,table_sd(skin_points(run,side,H[knots],ids)).min(1)) if tbl else None
        for it in range(80):
            P=pts(q);local=P@inv[:,:3,:3].transpose(0,2,1)+inv[:,None,:3,3]
            x=o3.core.Tensor(np.ascontiguousarray(local,'f'));hit=tree.compute_closest_points(x,nthreads=1)['points'].numpy()
            sd=tree.compute_signed_distance(x,nthreads=1).numpy();vec=local-hit
            nor=(vec/np.maximum(np.linalg.norm(vec,axis=2,keepdims=True),1e-12))*np.sign(sd)[:,:,None]@inv[:,:3,:3]
            inds=[];normals=[];res=[]
            for group in groups:
                ix=group[np.abs(sd[:,group]-.0015).argmin(1)]
                inds.append(ix);normals.append(nor[row,ix]);res.append(sd[row,ix]*1000-1.5)
            for ix in np.argpartition(sd,2,axis=1)[:,:3].T:
                ix=ix.copy();v=np.minimum(0,sd[row,ix]*1000+1.5)
                wt=4 if raw else 1.5
                inds.append(ix);normals.append(nor[row,ix]*(v<0)[:,None]*wt);res.append(v*wt)
            if tbl:
                eq,top=tbl;gap=table_sd(P);ix=gap.argmin(1);p=P[row,ix];hor=p[:,:2]@eq[:,:2].T+eq[:,2];which=hor.argmax(1)
                gn=np.c_[eq[which,:2],np.zeros(N)];gn[hor[row,which]<p[:,2]-top]=[0,0,1]
                v=np.minimum(0,(gap[row,ix]-floor)*1000-1.5)
                inds.append(ix);normals.append(gn*(v<0)[:,None]*4);res.append(v*4)
            inds=np.stack(inds,1);normals=np.stack(normals,1);res=np.stack(res,1)
            J=np.empty((N,len(res[0]),6));J[:,:,:3]=normals
            for i in range(3):
                p=q.copy();p[:,i+3]+=.00002
                J[:,:,3+i]=((pts(p)-P)[row[:,None],inds]*normals).sum(2)*5e7
            jt=J.transpose(0,2,1);penalty=np.array([.025]*3+[3]*3)
            dx=np.linalg.solve(jt@J+np.diag(penalty+1),-jt@res[...,None]-(q*penalty)[...,None])[:,:,0]
            q[:,:3]+=np.clip(dx[:,:3],-.8,.8);q[:,3:]+=np.clip(dx[:,3:],-.035,.035)
            t=q[:,:3]+1000*oldshift;t*=np.minimum(1,(65 if raw else 21.2)/np.maximum(np.linalg.norm(t,axis=1),1e-10))[:,None];q[:,:3]=t-1000*oldshift
            rv=q[:,3:];rv*=np.minimum(1,.37/np.maximum(np.linalg.norm(rv,axis=1),1e-10))[:,None]
        ts=np.arange(len(G));w=np.clip(np.minimum(ts-b+32,z+31-ts)/32,0,1);w=(w*w*(3-2*w))[:,None]
        delta=gaussian_filter1d(np.stack([np.interp(ts,knots,v) for v in q.T],1),3,axis=0)*w
        d['local'][:,c,:3,3]+=(G[:,h.parents[c],:3,:3].transpose(0,2,1)@delta[:,:3,None])[:,:,0]*.001
        parentR=G[:,h.parents[j],:3,:3]
        d['local'][:,j,:3,:3]=parentR.transpose(0,2,1)@R.from_rotvec(delta[:,3:]).as_matrix()@parentR@d['local'][:,j,:3,:3]
        receipts.append(dict(side=side,hold=[b,z],max_wrist_deg=float(np.rad2deg(np.linalg.norm(delta[:,3:],axis=1)).max())))
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    write(dst/'solver.json',dict(read(src/'solver.json'),wrist_surface=receipts))
    if raw:return
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number,arm)
if __name__=='__main__':optimize(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),len(sys.argv)>4)

"""Select an exterior, opposed native grasp and transport it in the recorded object's local frame."""
from surface_fit import *
def candidate(k,number):
    src=root/'final'/k;cfg=read(src/'source-config.json');d=dict(np.load(src/'worker.npz'));G=h.fk(d['local'],d['world_transform']);n=len(G)
    geo=Geometry(run,dict(cfg['views'][cfg['default_view']]['input'],key=k));reports=[]
    for event,me in zip(cfg['interaction_windows'],read(src/'grasp.json')['events']):
        tree,T=surface(geo,event)
        if tree is None:raise ValueError('rigid object frame required')
        s=me['side'];b,z=me['begin'],me['end'];j=h.idx(s+'_Hand');c=h.idx(s+'_Clavicle');t=np.arange(n)
        skin=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'));basis=list(np.unique(np.r_[np.arange(b+3,z-2,9),int((b+z)/2)]));candidates=[]
        cloud=[];distal=[];finger_ids=[]
        for name in ('Thumb','Index','Mid','Ring','Pinky'):
            for a in (1,2,3):
                ji=h.idx(s+'_'+name+str(a));finger_ids.append(ji)
                ids=np.flatnonzero(skin['dom']==ji);ids=ids[np.linspace(0,len(ids)-1,min(30,len(ids)),dtype=int)]
                if a==3:distal.append(np.arange(len(cloud),len(cloud)+len(ids)))
                cloud.extend(ids)
        ps=skin_points(run,s,G[basis],cloud);pt=ps@T[basis,:3,:3].transpose(0,2,1)+T[basis,None,:3,3]
        dirs=np.array([[a,b,c] for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if (a,b,c)!=(0,0,0)],float)
        dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        offsets=np.vstack([np.zeros(3),*(dirs*r for r in (.006,.012,.019,.027,.037,.049))])
        wrists=T@G[:,j]
        for i,frame in enumerate(basis):
            P=pt[i]+offsets[:,None]
            D=tree.compute_signed_distance(o3.core.Tensor(np.ascontiguousarray(P,'f')),nthreads=1).numpy()*1000
            pads=[np.abs(D[:,ids]).min(1) for ids in distal];gap=np.minimum.reduce(pads[1:]);thumb=pads[0]
            depth=np.maximum(0,-D.min(1))
            # Prioritize exterior support and thumb opposition over the minimum offset.
            scores=np.maximum(depth-1,0)**2*4+np.maximum(thumb-2,0)**2+np.maximum(gap-2,0)**2+np.linalg.norm(offsets,axis=1)*55
            for oi in np.argsort(scores)[:2]:
                pose=wrists[frame].copy();pose[:3,3]+=offsets[oi]
                location=np.linalg.norm(wrists[b:z,:3,3]-pose[:3,3],axis=1)
                a=R.from_matrix(wrists[b:z,:3,:3].transpose(0,2,1)@pose[:3,:3]).magnitude()
                score=scores[oi]+np.median(location)*50+np.percentile(location,90)*22+float(np.median(a))*1.2
                candidates.append((score,frame,oi,float(depth[oi]),float(thumb[oi]),float(gap[oi]),pose))
        best=min(candidates,key=lambda x:x[0]);score,frame,oi,depth,thumb,other,pose=best
        w=np.clip(np.minimum(t-b+38,z+37-t)/38,0,1);w=w*w*(3-2*w)
        active=np.clip(t,b,z-1);desired=np.linalg.inv(T[active])@pose
        # Extend end corrections relative to each true motion to avoid discontinuous wrist targets.
        baseline=G[:,j];move=(desired[:,:3,3]-baseline[active,:3,3])*w[:,None]
        d['local'][:,c,:3,3]+=(G[:,h.parents[c],:3,:3].transpose(0,2,1)@move[:,:,None])[:,:,0]
        rv=R.from_matrix(desired[:,:3,:3]@baseline[active,:3,:3].transpose(0,2,1)).as_rotvec()
        rot=R.from_rotvec(w[:,None]*rv).as_matrix();par=G[:,h.parents[j],:3,:3]
        d['local'][:,j,:3,:3]=par.transpose(0,2,1)@rot@par@d['local'][:,j,:3,:3]
        for f in finger_ids:
            old=d['local'][:,f,:3,:3].copy();delta=R.from_matrix(old.transpose(0,2,1)@old[frame]).as_rotvec()
            d['local'][:,f,:3,:3]=old@R.from_rotvec(w[:,None]*delta).as_matrix()
        reports.append(dict(side=s,hold=[b,z],reference_frame=int(frame),shift_object_m=offsets[oi].tolist(),template_depth_mm=depth,template_thumb_mm=thumb,template_other_digit_mm=other))
    dst=root/'digit-fits'/str(number)/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),object_frame_grasps=reports))
    print(k,reports,flush=True)
if __name__=='__main__':candidate(sys.argv[1],int(sys.argv[2]))

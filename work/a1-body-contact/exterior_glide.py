"""Choose a small continuous hand displacement using exterior pad pairs and the entire digit skin."""
from surface_fit import *
def correct(k,num):
    base=root/'final'/k;cfg=read(base/'source-config.json');d=dict(np.load(base/'worker.npz'));fit=dict(np.load(root/'digit-fits/70'/k/'worker.npz'))
    l=d['local'];jj=[i for i,s in enumerate(h.names) if any(p in s for p in ('Thumb','Index','Mid','Ring','Pinky'))];l[:,jj]=fit['local'][:,jj]
    g=h.fk(l,d['world_transform']);n=len(g);ts=np.arange(n);geo=Geometry(run,dict(cfg['views'][cfg['default_view']]['input'],key=k))
    dirs=np.array([[x,y,z] for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)],float)
    dirs/=np.linalg.norm(dirs,axis=1)[:,None];offset=np.concatenate([np.zeros((1,3)),*(r*dirs for r in ([.006,.014,.022,.032,.044,.058,.075] if num==103 else [.005,.011,.017,.0215]))]);receipts=[]
    for ev,me in zip(cfg['interaction_windows'],read(base/'grasp.json')['events']):
        tree,T=surface(geo,ev);b,z=me['begin'],me['end'];s=me['side'];knots=np.unique(np.r_[np.arange(b,z,6),z-1]);skin=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'));ids=[];distal=[]
        for nm in ('Thumb','Index','Mid','Ring','Pinky'):
            for a in (1,2,3):
                sel=np.flatnonzero(skin['dom']==h.idx(s+'_'+nm+str(a)))
                take=sel[np.linspace(0,len(sel)-1,min(55,len(sel)),dtype=int)]
                if a==3:distal.append(np.arange(len(ids),len(ids)+len(take)))
                ids.extend(take)
        P=skin_points(run,s,g[knots],ids);P=P@T[knots,:3,:3].transpose(0,2,1)+T[knots,None,:3,3]
        costs=[]
        for ix,p in enumerate(P):
            X=p[None]+offset[:,None];sd=tree.compute_signed_distance(o3.core.Tensor(np.ascontiguousarray(X,'f')),nthreads=1).numpy()*1000
            pads=np.stack([np.abs(sd[:,j]).min(1) for j in distal],1);thumb=pads[:,0];other=pads[:,1:].min(1)
            dep=np.maximum(0,-sd.min(1)-2)
            costs.append(dep**2*3+np.maximum(0,thumb-2)**2+np.maximum(0,other-2)**2+.15*np.linalg.norm(offset*1000,axis=1))
        prev=costs[0];back=[];transition=np.linalg.norm(offset[:,None]-offset[None],axis=2)**2*150000
        for cost in costs[1:]:
            values=prev[:,None]+transition;ix=values.argmin(0);back.append(ix);prev=values[ix,np.arange(len(ix))]+cost
        ix=prev.argmin();ixs=[ix]
        for x in reversed(back):ix=x[ix];ixs.append(ix)
        world=(T[knots,:3,:3].transpose(0,2,1)@offset[ixs[::-1],:,None])[:,:,0]
        w=np.clip(np.minimum(ts-b+32,z+31-ts)/32,0,1)
        move=gaussian_filter1d(np.stack([np.interp(ts,knots,v) for v in world.T],1),3.6,axis=0)*(w*w*(3-2*w))[:,None]
        j=h.idx(s+'_Clavicle');l[:,j,:3,3]+=(g[:,h.parents[j],:3,:3].transpose(0,2,1)@move[:,:,None])[:,:,0]
        receipts.append(dict(side=s,begin=b,end=z,knots=knots.tolist(),displacements_m=world.round(6).tolist()))
    dst=root/'digit-fits'/str(num)/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(base/'solver.json'),exterior_glide=receipts))
    if num!=103:
        inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);inspect_grasp(k,dst);certify(k,num)
if __name__=='__main__':correct(sys.argv[1],int(sys.argv[2]))

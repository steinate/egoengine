from cup_table_fit import *
def diagnose_collider(v):
    src,z,g,eq,h=setup(v=v);res=[]
    for j,e in enumerate(specs[K]['windows']):
        a=e['begin'];b=e['end'];s=e['side'];sk=skins[s];tri,T=extract(K,j);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));geo=Geometry(run,dict(specs[K]['input'],key=K));tar=target_for(geo,e,z)
        probe=HERE/'airborne'/v/K/str(j)/'probe.npz';zz=np.load(probe);l,r=read(probe.with_name('meta.json'))['frames'];f=l;u=g[f];P=sk.points(u)*.001;Q=(P-T[f,:3,3])@T[f,:3,:3]
        sc,mt=tar(f);gaps=sc.compute_signed_distance(tensor(P@mt[:3,:3].T+mt[:3,3]),nthreads=1,nsamples=3).numpy()
        exact=tree.compute_signed_distance(tensor(Q),nthreads=1,nsamples=3).numpy()
        print(s,'exact vs gate vertex min',gaps.min()*1e3,exact.min()*1e3,'diff',np.abs(exact-gaps).max()*1e3,flush=True)
        dom=sk.bones[sk.coeff[:,:,3].argmax(1)];d={}
        for nm in [k[8:] for k in zz if k.startswith('after_g_')]:
            verts=zz['after_g_'+nm]@zz['after_rot_'+nm][0].T+zz['after_pos_'+nm][0];verts=(verts-T[f,:3,3])@T[f,:3,:3]
            hh=ConvexHull(verts);tr=verts[hh.simplices];dense=np.concatenate([verts,tr.mean(1),(tr[:,0]+tr[:,1])*.5,(tr[:,0]+tr[:,2])*.5,(tr[:,1]+tr[:,2])*.5]);proxy=tree.compute_signed_distance(tensor(dense),nthreads=1,nsamples=3).numpy().min()*1000
            ids=dom==names.index(nm);d[nm]=(round(float(exact[ids].min()*1e3),2),round(float(proxy),2))
        print(s,d,flush=True);res.append(d)
    return res

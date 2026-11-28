"""Check distributed opposing digit patches on distinct native material surfaces across the whole interval."""
from fit_surface import *
from scipy.spatial.distance import cdist
for k in jobs:
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    p=root/'smooth'/k/'worker.npz';z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(m,key=k));events=[]
    for e in row['config']['interaction_windows']:
        sc,inv=surface(geo,e);s=e['side'][0].upper();sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
        if sc is None:continue
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));out=[]
        for f in range(a,b):
            P=sk.points(g[f])*.001@inv[f,:3,:3].T+inv[f,:3,3];near=sc.compute_closest_points(tensor(P),nthreads=1);pt=near['points'].numpy();no=near['primitive_normals'].numpy().astype(float);dist=np.linalg.norm(P-pt,axis=1)
            # Resolve ambiguous reversed winding with the actual external side of each closed surface.
            outside=1-2*sc.compute_occupancy(tensor(P),nthreads=1,nsamples=3).numpy()
            no*=np.where(np.sum((P-pt)*no,1)*outside<0,-1,1)[:,None];close=[ids[(dist[ids]<=.004)&(outside[ids]>0)] for ids in sk.tip]
            match=None
            for j,B in enumerate(close[1:],1):
                A=close[0]
                if len(A)<3 or len(B)<3:continue
                d=pt[B][None]-pt[A][:,None];gap=np.linalg.norm(d,axis=2);u=d/np.maximum(gap[:,:,None],1e-9)
                opposed=(no[A]@no[B].T<np.cos(np.deg2rad(100)))&(gap>.004)&(gap<.1)&(np.sum(no[A][:,None]*u,axis=2)<-.20)&(np.sum(no[B][None]*u,axis=2)>.20)
                ia,ib=np.where(opposed)
                if len(np.unique(ia))<3 or len(np.unique(ib))<3:continue
                # Count independent surface samples rather than repeated co-located vertices.
                if not all(np.linalg.norm(np.ptp(pt[idx],axis=0))>.001 for idx in (A[ia],B[ib])):continue
                match=dict(digit=j,thumb_vertices=len(np.unique(ia)),other_vertices=len(np.unique(ib)));break
            out.append({'frame':f,'opposition':match,'minimum_gaps_mm':[float(1000*dist[ids].min()) for ids in sk.tip]})
        events.append({'begin':a,'end':b,'side':s,'frames':out})
    (root/(k+'.patches.json')).write_text(json.dumps(dict(worker_sha256=sha(p),events=events)))

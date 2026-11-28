"""Rank transported pinch sites by actual free space for opposed pads and the outward hand."""
import numpy as np
from review import objtree,tensor

def unit_rows(v):
    return v/np.maximum(1.e-10,np.linalg.norm(v,axis=-1,keepdims=True))

def rank_sites(cloth,tri,edge,possible,frames,top,eq,initial_cost):
    order=possible[np.argsort(initial_cost[possible])]
    if not len(order):return []
    y=cloth[frames[0]];centers=y[edge].mean(1)
    # Sample throughout the co-moving border, including sites away from the robot's own contact.
    selected=[int(order[0])];dist=np.linalg.norm(centers[order]-centers[selected[0]],axis=1)
    while len(selected)<min(100,len(order)):
        idx=dist.argmax()
        if dist[idx]<.004:break
        h=order[idx];selected.append(int(h));dist=np.minimum(dist,np.linalg.norm(centers[order]-centers[h],axis=1))
    ed=edge[selected];lookup={tuple(sorted(map(int,v))):i for i,v in enumerate(ed)}
    adj=[[] for _ in ed]
    for i,j,l in tri:
        for a,b,c in [(i,j,l),(j,l,i),(l,i,j)]:
            pos=lookup.get(tuple(sorted((int(a),int(b)))))
            if pos is not None:adj[pos].append(c)
    third=[]
    for (u,v),faces in zip(ed,adj):
        f=np.asarray(faces);norm=unit_rows(np.cross(y[v]-y[u],y[f]-y[u]))
        third.append(f[np.argmax(abs(norm[:,2]))])
    # Roll the thumb-index jaw about the seam. Use a single material-relative orientation across the fold.
    angles=np.linspace(-1.28,1.28,9);penalties=[];valid=[]
    for f in frames:
        y=cloth[f];c=y[ed].mean(1);t=unit_rows(y[ed[:,1]]-y[ed[:,0]]);raw=y[third]-c
        outward=-unit_rows(raw-t*(raw*t).sum(1,keepdims=True));n=unit_rows(np.cross(t,outward))
        jaw=n[:,None]*np.cos(angles)[None,:,None]+outward[:,None]*np.sin(angles)[None,:,None]
        out=outward[:,None]*np.cos(angles)[None,:,None]-n[:,None]*np.sin(angles)[None,:,None]
        probes=np.stack([c[:,None]+out*along+jaw*offset for along,offset in ((.003,.005),(.003,-.005),(.012,.007),(.012,-.007),(.026,0.),(.055,0.))],axis=-2)
        sc=objtree(y,tri);gap=sc.compute_distance(tensor(probes.reshape(-1,3)),nthreads=1).numpy().reshape(probes.shape[:-1])
        lateral=(probes[...,:2]@eq[:,:2].T+eq[:,2]).max(-1);table_clear=np.maximum(lateral,probes[...,2]-top)
        margin=np.minimum(gap,table_clear)-np.array([.003,.003,.0045,.0045,.008,.015])
        deficit=np.maximum(0,-margin)*1000;penalties.append(deficit.max(-1));valid.append((deficit.max(-1)>.75).astype(float))
    penalty=np.stack(penalties);fail=np.stack(valid).mean(0)
    cost=(fail*34+np.quantile(penalty,.9,axis=0)*2+penalty.mean(0)).min(1)+initial_cost[selected]*16
    ranked=[] 
    for i in np.argsort(cost):
        h=selected[i]
        if all(np.linalg.norm(centers[h]-centers[p])>.009 for p in ranked):ranked.append(h)
        if len(ranked)==10:break
    return ranked

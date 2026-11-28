"""Resolve short crossing intervals on realized hand geometry with smooth compact wrist displacements."""
from fit_surface import *

def one(k):
    row=next(r for r in rows if r['key']==k); m=row['config']['views'][row['recorded_view']]['input']
    d=run/read(root/'keys.json')[k];p=d/'smooth'/k/'worker.npz';z=dict(np.load(p));x=z['local'].copy();cfg=read(p.with_name('config.json'));G=Geometry(run,dict(m,key=k));rec=[];saved={}
    evs=read(d/'result'/(k+'.json'))['events'];N=len(x);steps=np.arange(N)
    for idx,(e,ev) in enumerate(zip(cfg['interaction_windows'],evs)):
        s=ev['side'];wr=names.index(s+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
        faces=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];ed=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
        sc,inv=surface(G,e)
        if sc is None:continue
        T=np.linalg.inv(inv);g=fk(x,prior['parents'],z['world_transform'])
        for j,(lo,hi) in enumerate(ev['penetr']):
            start=lo-18;end=hi+18;w=np.clip((steps-start)/15,0,1)*np.clip((end-steps)/15,0,1);w=w*w*(3-2*w)
            ii=np.unique(np.r_[np.arange(max(0,lo-5),min(N,hi+7)),np.arange(max(0,start),min(N,end+1),4)])
            dirs=unit(np.r_[np.eye(3),-np.eye(3),np.array([[a,b,c] for a in [-1.,0.,1.] for b in [-1.,0.,1.] for c in [-1.,0.,1.] if abs(a)+abs(b)+abs(c)>1])]);best=None
            for size in [.001,.0025,.005,.009,.016,.027,.042,.067]:
                for U in dirs:
                    offset=(T[ii,:3,:3]@U)*(w[ii]*size)[:,None];y=x[ii].copy();reach(y,g[ii],s,offset,g[ii,wr,:3,:3]);Gf=fk(y,prior['parents'],z['world_transform']);score=0
                    for f,M in zip(ii,Gf):
                        pts=sk.points(M)*.001@inv[f,:3,:3].T+inv[f,:3,3];ds=sc.compute_distance(tensor(pts),nthreads=1).numpy()
                        if f>=ev['b'] and f<ev['end']:score+=8*max(0,ds.min()*1000-2.5)+3*max(0,sorted(ds[ids].min()*1000 for ids in sk.tip)[1]-6)
                        if ds.min()<.011:score+=min(55,raycross(sc,pts,ed[ds[ed].min(1)<.020]))*3
                        if best and score>best[0]:break
                    score+=size*5
                    if best is None or score<best[0]:best=(score,size,U.copy())
                if best and best[0]<1:break
            cost,size,U=best;off=(T[:,:3,:3]@U)*(w*size)[:,None];reach(x,g,s,off,g[:,wr,:3,:3]);g=fk(x,prior['parents'],z['world_transform']);saved[str(idx)+'_'+str(j)]=off
            rec.append(dict(side=s,interval=[lo,hi],offset_m=(U*size).tolist(),objective=float(cost)))
    write_task(row,p,cfg,z,x,np.load(m['worker'])['local'],rec,saved)
for k in jobs:one(k)

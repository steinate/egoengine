from surface import *
k=sys.argv[1];d=np.load(REG/k/'worker.npz');m=make_model(k,d);L,f,fs,fk,tab,top,z,s,typ,*_=m
a=np.load(WORK/k/'before.npy');g=Rig(RUN).fk(d['local'],d['world_transform'])
for side in range(3):
 for j in np.unique(np.r_[a[:,side,0].argmin(),0,150,246]).astype(int):
    p=L@g[j,:,:3,:].transpose(0,2,1).reshape(-1,3); inside=(p@tab[:,:3].T+tab[:,3]>=0).all(1);q=inside&(s==side);n=np.flatnonzero(q);v=n[np.argmin(p[n,2])] if len(n) else None
    if v is not None:print(side,j,'min',np.round(p[v],3),'type',typ[v],'min per type',[round((p[q&(typ==n),2].min(initial=5)-top)*1000) for n in range(3)])

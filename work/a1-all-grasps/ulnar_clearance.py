"""Retract only the non-load-bearing ring and little fingers of the precision grasp."""
from trajectory import *
k='insert_the_markpen_in_penholder_right_arm';side='R';row=specs[k];sk=skins[side];src=folder/'trajectory'/k;z=dict(np.load(src/'worker.npz'));x=z['local'];n=len(x);g=fk(x,prior['parents'],z['world_transform']);cs=np.asarray(tables[k]['corners']);eq=ConvexHull(cs[:,:2]).equations
group=[names.index('R_'+digit+str(j)) for digit in DIGITS[-2:] for j in (1,2,3)];rest=prior['rest'][group,:3,:3];t=np.arange(n);w=ease((t-185)/30)*ease((349-t)/27)
frames=np.unique(np.r_[np.arange(196,337,5),[216,293,310,321]]);options=[]
def edit(base,weight,Q):
    y=base.copy();fingers(y,group,Q,weight);return y
def test(Q):
    y=edit(x[frames],w[frames],Q);gg=fk(y,prior['parents'],z['world_transform']);vv=np.stack([sk.points(G)*.001 for G in gg]);depth=np.minimum(-(vv[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(cs[:,2])-vv[:,:,2]).max(1)*1000
    return depth.max(),gg,vv
for flex in (0,18,34,50,68,82):
 for spread in (-13,0,12):
    for tilt in (-9,8):
        vec=np.array([[np.deg2rad((1+idx)*spread*.5),np.deg2rad(tilt),np.deg2rad(flex*.65)] if j==0 else [0.,0.,np.deg2rad(flex*(1. if j==1 else .7))] for idx in range(2) for j in range(3)])
        Q=rest@R.from_rotvec(vec).as_matrix();d,_,_=test(Q);options.append((max(0,d-1)**2+.001*abs(flex),flex,spread,tilt,Q))
for label in ('pour_Baijiu_right_arm','pour_water_right_arm','insert_the_flower_in_vase_right_arm','rotate_the_right_hearth_right_arm_clockwise'):
    source=specs[label];y=np.load(source['input']['worker'])['local'];ev=source['windows'][0];a=ev.get('start',ev.get('begin'));b=ev.get('end_exclusive',ev.get('end'))
    for f in np.linspace(a,b-1,4).astype(int):
        Q=y[f,group,:3,:3];d,_,_=test(Q);options.append((max(0,d-1)**2,label,int(f),None,Q))
opts=[]
for cand in sorted(options,key=lambda q:q[0])[:32]:
    cost,*_,Q=cand;d,gg,vv=test(Q);cross=sum(bool(crossings(V*1000,sk,G,side)) for V,G in zip(vv,gg))
    opts.append((200*cross+cost,cand))
best=[]
for _,cand in sorted(opts,key=lambda q:q[0]):
    Q=cand[-1]
    if any(np.max(abs(Q-cc[-1]))<.08 for cc in best):continue
    best.append(cand)
    if len(best)==6:break
for i,(val,flex,spread,tilt,Q) in enumerate(best):
    y=edit(x,w,Q);o=folder/('ulnar'+str(i))/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=y));(o/'config.json').write_text(json.dumps(dict(parent='trajectory',digits=list(DIGITS[-2:]),native_reference=Q.tolist(),weight=w.tolist(),source_sha256=sha(src/'worker.npz'),worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__))));print(i,val,flex,spread,tilt,flush=True)

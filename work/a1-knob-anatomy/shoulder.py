"""Move the right shoulder slightly toward the work surface while pinning the hand in world space."""
from fit import *
from hashlib import sha256
k,src,_,a,(u,e,w)=setup('R')
p=B/k;cfg=json.loads((p/'config.json').read_text());z=dict(np.load(p/'worker.npz'))
g=fk(z['local'],parents,z['world_transform']);x=z['local'];world=z['world_transform'];n=len(x);f=np.arange(n)
root=int(np.flatnonzero(parents<0)[0]);wrist=g[:,w,:3,3];shoulder=g[:,u,:3,3];line=unit((wrist-shoulder).mean(0));line[2]=0;line=unit(line)
for delta in (.004,.006,.009,.012,.015,.018,.025):
    S=shoulder+delta*line;reach=unit(wrist-S)
    swivel=np.arange(-12,12.1,.5);C=[];poses=[];twists=[]
    for angle in swivel:
        pole=mv(axisrot(reach,np.deg2rad(angle)),g[:,e,:3,3]-shoulder)
        U,E,wr,el,angs,tw,ef,_=arm(S,wrist,g[:,w,:3,:3],pole,'R',(u,e,w))
        C.append(150*(np.maximum(0,abs(angs)-[29.8,14.85,2.])**2).sum(1)+.013*angle**2+1.6*np.maximum(0,abs(tw)-49)**2)
        poses.append((U,E,wr));twists.append(tw)
    if min(ef)<30:continue
    cost=np.array(C).T;trans=.55*(swivel[None,:]-swivel[:,None])**2
    prev=cost[0];back=[]
    for cr in cost[1:]:
        grid=prev[:,None]+trans;back.append(grid.argmin(0));prev=grid.min(0)+cr
    ix=[int(prev.argmin())]
    for q in reversed(back):ix.append(int(q[ix[-1]]))
    ix=np.array(ix[::-1]);U,E,wr=[np.stack([p0[j] for p0 in poses])[ix,f] for j in range(3)]
    y=x.copy();y[:,root,:3,3]+=world[:3,:3].T@(delta*line)
    y[:,u,:3,:3]=tr(g[:,parents[u],:3,:3])@U;y[:,e,:3,:3]=tr(U)@E;y[:,w,:3,:3]=wr
    out=dict(z,local=y);m=baseline('R',out,a,(u,e,w));gg=fk(y,parents,world)
    print(delta,m['elbow_flex'],m['wrist_dev'],m['wrist_flex'],m['elbow_lateral_peak_step_mm'])
    if max(map(abs,m['wrist_dev']))>15 or max(map(abs,m['wrist_flex']))>30 or m['elbow_lateral_peak_step_mm']>6:continue
    assert np.max(abs(gg[:,w]-g[:,w]))<1e-7
    cfg.update(shoulder_stance_shift_m=(line*delta).tolist(),elbow_swivel_adjustment_deg=swivel[ix].tolist());cfg['diagnostics']['after']=m;cfg['diagnostics']['forearm_twist_deg']=summary(np.asarray(twists)[ix,f])
    np.savez_compressed(p/'worker.npz',**out);cfg['worker_sha256']=sha256((p/'worker.npz').read_bytes()).hexdigest();(p/'config.json').write_text(json.dumps(cfg,indent=2))
    print('applied',delta,m['elbow_flex'],m['wrist_flex'],m['wrist_dev'],m['elbow_lateral_peak_step_mm'],cfg['diagnostics']['forearm_twist_deg']);break
else:print('no better stance')

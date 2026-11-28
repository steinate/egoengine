"""Separate only intersecting digits during entry/release, with a smooth, compactly supported correction."""
import sys
requested=[k for k in sys.argv[1:] if k.startswith('pour_water')]
from bake import *
sys.path.append(str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
from fit_handle import t,rot,torch,fn
def solve(k):
    d=folder/v/k;cfg=read(d/'config.json');c=context(k);sk=c['sk'];js=c['js'];z=dict(np.load(d/'worker.npz'));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);w=c['wr'];s=c['s']
    parts=[];gr=fk(prior['rest'][None],prior['parents'],np.eye(4))[0];rp=sk.points(gr)
    for i,ids in enumerate(sk.digit):
        ax=unit(rp[sk.tip[i]].mean(0)-gr[js[i,0],:3,3]*1000)
        parts.extend(np.array_split(ids[np.argsort(rp[ids]@ax)],8))
    sec=np.stack([np.resize(a,max(map(len,parts))) for a in parts]);coef=t(sk.coef);rest=t(prior['rest'][js,:3,:3]);caps=t(np.deg2rad([limits(names[i])[0]-.3 for i in js.ravel()]).reshape(5,3))
    history=[]
    for first,last in [(0,c['b']),(c['ev']['end_exclusive'],len(g))]:
        bad={i:crossings(sk.points(g[i]),sk,g[i],s) for i in range(first,last)};hit=[i for i,va in bad.items() if va]
        if not hit:continue
        l=max(first,min(hit)-7);r=min(last,max(hit)+8);f=np.arange(l,r);m=len(f)
        pairs=sorted(set((int(pair[0]),int(pair[1])) for i in hit for pair in bad[i]));ia,ib=torch.tensor([(i*8+a,j*8+b) for i,j in pairs for a in range(8) for b in range(8)],device='cuda').T
        init=t((np.linalg.inv(g[f,w])[:,None]@g[f])[:,sk.bones]);lm=t(x[f][:,js,:3,:3]);tr=t(x[f][:,js][...,:3,3]);up=t(np.stack([ease(np.minimum(f-l,r-1-f)/5)]).T)[:,:,None,None]
        ang=torch.zeros((m,5,3,3),device='cuda',requires_grad=True);opt=torch.optim.Adam([ang],lr=.009)
        def pose():
            rel=lm@rot(up*ang);q=torch.eye(3,device='cuda').expand(m,5,3,3);p=torch.zeros((m,5,3),device='cuda');bones={}
            for j in range(3):
                p=p+(q@tr[:,:,j,:,None]).squeeze(-1);q=q@rel[:,:,j]
                for digit,chain in enumerate(js):bones[chain[j]]=torch.cat([q[:,digit],p[:,digit,:,None]],-1)
            bm=torch.stack([bones[n] if n in bones else init[:,i,:3] for i,n in enumerate(sk.bones)],1)
            points=coef@bm.transpose(2,3).reshape(m,-1,3)*1000
            return points,rel
        for it in range(370):
            p,rel=pose();ps=p[:,sec];cen=ps.mean(2);axis=fn.normalize(cen[:,ib]-cen[:,ia],dim=-1).detach()
            overlap=fn.relu(1.35+(ps[:,ia]*axis[:,:,None]).sum(-1).amax(-1)-(ps[:,ib]*axis[:,:,None]).sum(-1).amin(-1))
            magn=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999))
            loss=overlap.square().amax(1).mean()+.03*overlap.square().mean()+500*fn.relu(magn-caps).square().mean()+18*ang.square().mean()+200*ang.diff(dim=0).square().mean()+800*ang.diff(n=2,dim=0).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if it in [180,290]:opt.param_groups[0]['lr']*=.35
        with torch.no_grad():mats=pose()[1].cpu().numpy()
        x[np.ix_(f,js.ravel(),np.arange(3),np.arange(3))]=mats.reshape(len(f),15,3,3)
        newg=fk(x[f],prior['parents'],z['world_transform']);remaining=sum(bool(crossings(sk.points(p),sk,p,s)) for p in newg);history.append([l,r,len(hit),remaining]);print(k,history[-1],flush=True)
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(transition_separation=history,worker_sha256=sha(d/'worker.npz'));(d/'config.json').write_text(json.dumps(cfg))
for k in requested:solve(k)

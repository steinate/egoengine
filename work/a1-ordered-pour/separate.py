"""Refine the native finger mesh on local contact patches using separating axes of nearby triangles."""
import sys
jobs=sys.argv[1:]
from plan import *
from fit_handle import rot,t,torch,fn
from itertools import combinations
def pairs(p,sk):
    out=[]
    for i,j in combinations(range(5),2):
        A=sk.faces[i];B=sk.faces[j];a=p[A];b=p[B];ca=a.mean(1);cb=b.mean(1);ra=np.linalg.norm(a-ca[:,None],axis=2).max(1);rb=np.linalg.norm(b-cb[:,None],axis=2).max(1)
        near=cKDTree(cb).query_ball_point(ca,ra+rb.max()+2);ia=np.repeat(np.arange(len(near)),list(map(len,near)));ib=np.fromiter((v for row in near for v in row),int)
        if not len(ia):continue
        aa=a[ia];bb=b[ib];h=((aa.min(1)-1.8<bb.max(1))&(bb.min(1)-1.8<aa.max(1))).all(1)
        if h.any():out.append(np.c_[A[ia[h]],B[ib[h]]])
    return np.concatenate(out) if out else np.empty((0,6),int)
def refine(k):
    c=context_for(k);sk=c['sk'];js=c['js'];w=c['wr'];f=c['f'];base=c['z']['local'][f];g=c['g0'];O=c['O'][f];W=g[w];mat=t((np.linalg.inv(W)@g)[sk.bones,:3]);coef=t(sk.coef);tr=t(base[js,:3,3]);orig=base[js,:3,:3];rg=np.linalg.solve(O,W);C=dict(np.load(HERE/k/'bank.npz'));outputs=[];tree=c['tree'];T=c['T'][c['b']];rest=t(prior['rest'][js,:3,:3]);caps=t(np.deg2rad([limits(names[j])[0]-.5 for j in js.ravel()]).reshape(5,3))
    for i in np.argsort(C['loss'])[:6]:
        Q=t(C['wrist'][i]);Y=t(C['pos'][i]);rel0=t(C['digits'][i]);rv=torch.zeros((5,3,3),device='cuda',requires_grad=True);dv=torch.zeros(3,device='cuda',requires_grad=True);opt=torch.optim.Adam([rv,dv],lr=.006);patches=None
        def pose0():
            q=torch.eye(3,device='cuda').expand(5,3,3);p=torch.zeros((5,3),device='cuda');bones={};rel=rel0@rot(rv)
            for j in range(3):
                p=p+(q@tr[:,j,:,None]).squeeze(-1);q=q@rel[:,j]
                for h,chain in enumerate(js):bones[chain[j]]=torch.cat([q[h],p[h,:,None]],-1)
            bm=torch.stack([bones[n] if n in bones else mat[j] for j,n in enumerate(sk.bones)]);return (coef@bm.transpose(-1,-2).reshape(-1,3)*1000)@Q.T+Y+dv,rel
        for it in range(190):
            P,rel=pose0()
            if it%7==0:
                pp=P.detach().cpu().numpy();indices=pairs(pp,sk);Ia=torch.tensor(indices[:,:3],device='cuda');Ib=torch.tensor(indices[:,3:],device='cuda')
                q=(pp*.001-T[:3,3])@T[:3,:3];r=tree.compute_closest_points(tensor(q),nthreads=1);cp=r['points'].numpy();cp0=cp@T[:3,:3].T+T[:3,3];nr=r['primitive_normals'].numpy()@T[:3,:3].T
                # Orient normals from the actual outer material sections, including the inner face of the bar.
                F=c['F'];iz=np.searchsorted(F['z']*1000,pp[:,2]).clip(0,len(F['z'])-1)
                if c['water']:rad=handle_surface(cp0*1000,F)[2]
                else:rad=unit(cp0[:,:2]-F['centers'][iz])
                flip=(nr[:,:2]*rad).sum(1)<0;nr[flip]*=-1;N=t(nr);CP=t(cp0*1000)
                near=(np.linalg.norm(q-cp,axis=1)<.012)&(pp[:,2]>F['z0']*1000-6)&(pp[:,2]<F['z1']*1000+6);near=torch.tensor(near,device='cuda')
                groups=[c['palm'],*c['pads']];target=C['targets'][i];idx=[h[np.argsort(np.linalg.norm(pp[h]-target[j],axis=1))[:9]] for j,h in enumerate(groups)]
            D=((P-CP)*N).sum(1);loss=120*fn.relu(-1.55-D[near]).square().amax()
            if len(Ia):
                A=P[Ia];B=P[Ib];ea=A.roll(1,1)-A;eb=B.roll(1,1)-B
                with torch.no_grad():
                    axes=torch.cat([torch.cross(ea[:,0],ea[:,1],dim=-1)[:,None],torch.cross(eb[:,0],eb[:,1],dim=-1)[:,None],torch.cross(ea[:,:,None],eb[:,None],dim=-1).reshape(-1,9,3)],1);axes=fn.normalize(axes,dim=-1);lo=A.detach()@axes.transpose(1,2);hi=B.detach()@axes.transpose(1,2);ab=hi.amin(1)-lo.amax(1);ba=lo.amin(1)-hi.amax(1);val=torch.maximum(ab,ba);val[axes.norm(dim=-1)<.9]=-100;idx0=val.argmax(1);ix=torch.arange(len(A),device='cuda');ax=axes[ix,idx0]*torch.where(ab[ix,idx0]>ba[ix,idx0],1.,-1.)[:,None]
                gap=(B*ax[:,None]).sum(-1).amin(1)-(A*ax[:,None]).sum(-1).amax(1);bad=fn.relu(1.05-gap);loss+=85*bad.square().topk(min(12,len(bad))).values.mean()+9*bad.square().mean()
            for j,h in enumerate(idx):
                d=(P[h]-CP[h]).norm(dim=1);loss+=2.7*(d-.65).square().mean()+.18*(P[h].mean(0)-t(target[j])).square().sum()
            ztip=torch.stack([P[a,2].mean() for a in c['pads'][1:]]);loss+=24*fn.relu(10-c['sign']*(ztip[:-1]-ztip[1:])).square().sum()+.5*(ztip-t(target[2:,2])).square().mean()
            angles=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999))
            loss+=10000*fn.relu(angles-caps).square().sum()+30*rv.square().sum()+.8*dv.square().sum()
            opt.zero_grad();loss.backward();opt.step()
            if it in [96,145]:opt.param_groups[0]['lr']*=.4
            if it in [64,125,189]:
                P,rel=pose0();outputs.append(dict(digits=rel.detach().cpu().numpy(),wrist=C['wrist'][i],pos=(Y+dv).detach().cpu().numpy(),parameters=[*C['parameters'][i],i,it],targets=target.copy(),loss=float(loss.detach())))
    np.savez_compressed(HERE/k/'safe.npz',**{n:np.stack([a[n] for a in outputs]) for n in outputs[0]});print(k,len(outputs),flush=True)
if __name__=='__main__':
    for k in jobs:refine(k)

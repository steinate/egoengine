from handle import *
sys.path.append(str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
import torch
from torch.nn import functional as fn
from scipy.spatial.transform import Rotation
def t(x):return torch.as_tensor(np.array(x),dtype=torch.float,device='cuda')
def rot(v):
    x,y,z=v.unbind(-1);o=x*0;K=torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*x.shape,3,3);n=v.norm(dim=-1)[...,None,None]
    return torch.eye(3,device=v.device)+torch.sinc(n/np.pi)*K+.5*torch.sinc(n/(2*np.pi)).square()*(K@K)
def solve(k):
    c=load(k);sk,h,g,js,b,end,s,wr,F,O,groups=[c[n] for n in ('sk','h','g','js','b','ev','s','wr','F','O','groups')];end=end['end_exclusive'];f=(b+end)//2
    iw=np.linalg.inv(g[f,wr]);gb=iw@g[f];W=np.linalg.inv(O[f])@g[f,wr];W[:3,3]*=1000
    p=(sk.points(g[f])-O[f,:3,3]*1000)@O[f,:3,:3];print(k,'before',measure(p,c),flush=True)
    inward=c['inward'];origin=np.arctan2(inward[1],inward[0]);z0,z1=F['z0']*1000,F['z1']*1000;mid=(z0+z1)/2
    order=np.sign(np.mean(p[groups[2],2])-np.mean(p[groups[5],2])) or 1
    def anchor(theta,z):
        z=np.clip(z,z0+.8,z1-.8);u=np.array([np.cos(theta),np.sin(theta)]);ii=abs(F['z']*1000-z).argmin();r=(F['profile'][ii]*1000/np.maximum(.00001,F['dirs']@u)).min()
        if 'anchors' in F:
            bearing=(theta%(2*np.pi))/(2*np.pi)*len(F['dirs']);j=int(bearing);frac=bearing-j
            xy=F['anchors'][ii,j]*(1-frac)+F['anchors'][ii,(j+1)%len(F['dirs'])]*frac
            return np.r_[xy*1000+.6*u,z]
        return np.r_[F['centers'][ii]*1000+u*(r+.55),z]
    broad='--broad' in sys.argv
    sets=[(tw,sg,shift) for tw in [-30,0,30] for sg in (-1,1) for shift in [-5,5]]
    targets=[];B=len(sets)
    for tw,sg,dh in sets:
        bearings=np.deg2rad([180+tw*.25,sg*(155 if broad else 115)+tw,sg*24+tw,sg*10+tw,-sg*5+tw,-sg*18+tw,*([sg*89+tw]*4)])+origin
        heights=mid+dh+order*np.array([0,11,17,6,-6,-17,17,6,-6,-17])
        targets.append([anchor(a,v) for a,v in zip(bearings,heights)]+([anchor(bearings[0]+np.deg2rad(da),mid+dh+dz) for da,dz in [(-20,-6),(20,5),(0,0)]] if broad else []))
    target=t(targets);init=t(gb[sk.bones]);coef=t(sk.coef)
    mats=t(c['z']['local'][f,js,:3,:3]);trs=t(c['z']['local'][f,js,:3,3]);rest=t(h['rest'][js,:3,:3])
    angles=torch.zeros((B,5,3,3),device='cuda',requires_grad=True);translation=torch.zeros((B,3),device='cuda',requires_grad=True);rv=torch.zeros_like(translation).requires_grad_()
    def pose():
        rel=mats@rot(angles);Q=torch.eye(3,device='cuda').expand(B,5,3,3);pos=torch.zeros((B,5,3),device='cuda');bones={}
        for i in range(3):
            pos=pos+(Q@trs[:,i,:,None]).squeeze(-1);Q=Q@rel[:,:,i]
            for j,digit in enumerate(js):bones[digit[i]]=torch.cat((Q[:,j],pos[:,j,:,None]),-1)
        bm=torch.stack([bones[n] if n in bones else init[i,:3].expand(B,3,4) for i,n in enumerate(sk.bones)],1)
        points=coef@bm.transpose(1,2).reshape(B,3,-1).transpose(1,2)*1000;q=rot(rv)@t(W[:3,:3]);p=t(W[:3,3])+translation*20
        return points@q.transpose(1,2)+p[:,None],q,p,rel
    restg=fk(h['rest'][None],h['parents'],np.eye(4))[0];rpts=sk.points(restg);sections=[]
    for j,ids in enumerate(sk.digit):
        d=unit(rpts[sk.tip[j]].mean(0)-restg[js[j,0],:3,3]*1000);sections.extend(np.array_split(ids[np.argsort(rpts[ids]@d)],8))
    sec=np.stack([np.resize(a,max(map(len,sections))) for a in sections]);ia,ib=torch.tensor([(i,j) for i in range(40) for j in range(i+1,40) if i//8!=j//8],device='cuda').T
    sdf=t(F['grid']*1000)[None,None];lo=t(F['lo']*1000);hi=t(F['hi']*1000);optimizer=torch.optim.Adam([angles,translation,rv],lr=.025)
    frames=np.linspace(b,end-1,60).astype(int);sh,el,hand=[g[frames,sk.names.index(s+'_'+a),:3,3]*1000 for a in ('Upperarm','Forearm','Hand')]
    shoulders=t(np.einsum('fi,fij->fj',sh-O[frames,:3,3]*1000,O[frames,:3,:3]));span=t(np.linalg.norm(sh-el,axis=1)+np.linalg.norm(el-hand,axis=1))
    refine='--reachable' in sys.argv
    for it in range(760 if refine else 650):
        pts,q,p,rel=pose();uv=(pts-lo)/(hi-lo)*2-1;dist=fn.grid_sample(sdf,uv.clamp(-1,1)[None,None],align_corners=True,padding_mode='border')[0,0,0]+((uv-uv.clamp(-1,1))*(hi-lo)/2).norm(dim=-1)
        loss=30*fn.relu(.1-dist.min(1).values).square()
        if refine:
            loss+=65*fn.relu((p[:,None]-shoulders).norm(dim=-1)-span+2).square().amax(1)+40*fn.relu(.4-dist.min(1).values).square()+4*rv.square().sum(1)
        for j,ids in enumerate(groups+c['mid']+([groups[0]]*3 if broad else [])):
            delta=pts[:,ids]-target[:,j,None];near=delta.norm(dim=-1).topk(12 if j==0 else 6,largest=False).indices
            de=torch.gather(delta,1,near[:,:,None].expand(-1,-1,3));dg=torch.gather(dist[:,ids],1,near);loss+=([3,2.3,2,2,2,1.6,.32,.32,.32,.32,5,5,4][j])*(.3*de.square().sum(-1).mean(1)+2*(dg-.55).square().mean(1))
        vs=pts[:,sec];cen=vs.mean(2);n=fn.normalize(cen[:,ib]-cen[:,ia],dim=-1).detach()
        overlap=fn.relu(1.25+(vs[:,ia]*n[:,:,None]).sum(-1).amax(-1)-(vs[:,ib]*n[:,:,None]).sum(-1).amin(-1))
        loss+=28*overlap.square().topk(6).values.mean(1)
        aa=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-.999999,.999999))
        loss+=2000*fn.relu(aa-t(np.deg2rad([104,104,85]))).square().sum((1,2))+.16*translation.square().sum(1)+4*rv.square().sum(1)+5*angles.square().sum((1,2,3))+12*angles[:,:,:,0].square().sum((1,2))
        optimizer.zero_grad();loss.mean().backward();optimizer.step()
        if it in (320,485,575):
            for pg in optimizer.param_groups:pg['lr']*=.45
    pts,q,p,rel=pose();dest=here/k;dest.mkdir(exist_ok=True);np.savez_compressed(dest/('anatomical.npz' if 'anchors' in F else 'broad.npz' if broad else 'reachable.npz' if refine else 'candidates.npz'),wrist_rot=q.detach().cpu(),wrist_mm=p.detach().cpu(),finger=rel.detach().cpu(),targets=targets,sets=sets)
    print('done',k,[measure(v,c) for v in pts.detach().cpu().numpy()][::3],flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k.startswith('pour_water'):solve(k)

"""Fit a stable, ordered four-finger wrap with the material contact sector retained."""
import sys
jobs=sys.argv[1:]
from model import *
from fit_handle import torch,fn,t,rot
def fit(k):
    c=context_for(k);sk=c['sk'];js=c['js'];f=c['f'];g=c['g0'];F=c['F'];w=c['wr'];O=c['O'][f];x=c['z']['local'][f];rest=t(prior['rest'][js,:3,:3]);p=c['p'];pads=c['pads'];groups=[c['palm'],*pads];mid=c['mid'];sgn=c['sign'];pot=c['water']
    bank=[(sp,ang,cent) for sp in ([10.5,12.,13.] if pot else [12.,14.5,17.]) for ang in [-8,8] for cent in ([-8.,-5.] if pot else [-3.,0.])]
    B=len(bank);G=t((np.linalg.inv(g[w])@g)[sk.bones]);coef=t(sk.coef);W=np.linalg.inv(O)@g[w];base=t(x[js,:3,:3]);tr=t(x[js,:3,3]);cap=t(np.deg2rad([limits(names[j])[0]-.5 for j in js.ravel()]).reshape(5,3))
    dig=torch.zeros((B,5,3,3),device='cuda',requires_grad=True);offset=torch.zeros((B,3),device='cuda',requires_grad=True);wrv=torch.zeros_like(offset).requires_grad_()
    def pose():
        rel=base@rot(dig);Q=torch.eye(3,device='cuda').expand(B,5,3,3);P=torch.zeros((B,5,3),device='cuda');bones={}
        for j in range(3):
            P=P+(Q@tr[:,j,:,None]).squeeze(-1);Q=Q@rel[:,:,j]
            for i,chain in enumerate(js):bones[chain[j]]=torch.cat([Q[:,i],P[:,i,:,None]],-1)
        Bm=torch.stack([bones[n] if n in bones else G[j,:3].expand(B,3,4) for j,n in enumerate(sk.bones)],1)
        pts=coef@Bm.transpose(-1,-2).reshape(B,-1,3)*1000;Q=rot(wrv)@t(W[:3,:3]);P=t(W[:3,3]*1000)+offset*12
        return pts@Q.transpose(-1,-2)+P[:,None],Q,P,rel
    sdf=None
    if 'grid' in F:sdf=t(F['grid']*1000)[None,None];lo=t(F['lo']*1000);hi=t(F['hi']*1000)
    cent=t(F['centers']*1000);zs=t(F['z']*1000);rads=t(F.get('r',[0])*1000 if 'r' in F else [0])
    def dist(pts):
        if sdf is not None:
            uv=(pts-lo)/(hi-lo)*2-1;return fn.grid_sample(sdf,uv.clamp(-1,1)[None,None],align_corners=True,padding_mode='border')[0,0,0]+((uv-uv.clamp(-1,1))*(hi-lo)*.5).norm(dim=-1)
        v=((pts[:,:,2]-zs[0])/(zs[-1]-zs[0])*(len(zs)-1)).clamp(0,len(zs)-1.001);i=v.long();a=v-i;cn=cent[i]*(1-a[:,:,None])+cent[i+1]*a[:,:,None];return (pts[:,:,:2]-cn).norm(dim=-1)-(rads[i]*(1-a)+rads[i+1]*a)
    cn=F['centers'][abs(F['z']*1000-mid).argmin()]*1000
    def anchor(theta,z):
        i=abs(F['z']*1000-z).argmin();u=np.array([np.cos(theta),np.sin(theta)])
        if 'anchors' in F:
            v=(theta%(2*np.pi))/(2*np.pi)*len(F['dirs']);j=int(v);xy=1000*((1-v+j)*F['anchors'][i,j]+(v-j)*F['anchors'][i,(j+1)%len(F['dirs'])])
        else:
            r=F['r'][i] if 'r' in F else (F['profile'][i]/np.maximum(.0001,F['dirs']@u)).min()
            xy=(F['centers'][i]+r*u)*1000
        return np.r_[xy+u*.45,z]
    # Existing contacts set the side of approach, while pad centres have distinct axial lanes.
    near=[]
    for ids in groups:
        ds=dist(t(p[None]))[0,ids].detach().cpu().numpy();xy=p[ids[np.argsort(abs(ds))[:6]],:2].mean(0)-cn;near.append(np.arctan2(xy[1],xy[0]))
    targets=[];heights=[];pa=[]
    for space,tw,dh in bank:
        z=mid+dh+sgn*space*np.array([1.5,.5,-.5,-1.5]);heights.append(z)
        theta=np.array(near)+np.deg2rad(tw)*np.array([.4,.6,1,1,1,1]);targets.append([anchor(a,v) for a,v in zip(theta,[mid+dh,mid+dh+sgn*space,*z])])
    tx=t(targets);tz=t(heights)
    secs=[];rg=fk(prior['rest'][None],prior['parents'],np.eye(4))[0];rp=sk.points(rg)
    for i,ids in enumerate(sk.digit):
        ax=unit(rp[sk.tip[i]].mean(0)-rg[js[i,0],:3,3]*1000);secs.extend(np.array_split(ids[np.argsort(rp[ids]@ax)],7))
    sec=np.stack([np.resize(a,max(map(len,secs))) for a in secs]);pairs=[(i,j) for i in range(35) for j in range(i+1,35) if i//7!=j//7 and i%7>=2 and j%7>=2];ia,ib=torch.tensor(pairs,device='cuda').T
    opt=torch.optim.Adam([dig,offset,wrv],lr=.016)
    for it in range(560):
        P,Q,Y,rel=pose();D=dist(P);tips=torch.stack([P[:,ids].mean(1) for ids in pads[1:]],1)
        loss=14*(tips[:,:,2]-tz).square().mean(1)+85*fn.relu(10-sgn*(tips[:,:-1,2]-tips[:,1:,2])).square().sum(1)
        sections=P[:,sec];cen=sections.mean(2);later=cen[:,7:].reshape(B,4,7,3)[:,:,3:,2];loss+=7*fn.relu(6.-sgn*(later[:,:-1]-later[:,1:])).square().mean((1,2))
        n=fn.normalize(cen[:,ib]-cen[:,ia],dim=-1).detach();coll=fn.relu(1.6+(sections[:,ia]*n[:,:,None]).sum(-1).amax(-1)-(sections[:,ib]*n[:,:,None]).sum(-1).amin(-1))
        loss+=52*coll.square().topk(5).values.mean(1)+68*fn.relu(-D.amin(1)+.1).square()
        for j,ids in enumerate(groups):
            de=P[:,ids]-tx[:,j,None];ind=de.norm(dim=-1).topk(8 if j==0 else 6,largest=False).indices;ds=D[:,ids].gather(1,ind);err=torch.gather(de,1,ind[:,:,None].expand(-1,-1,3));loss+=(.42 if j==0 else .65)*err.square().sum(-1).mean(1)+(8 if j==0 else 12)*(ds-.4).square().mean(1)
        if pot:
            loss+=36*fn.relu(tips[:,0,2]-(min(mid+14.,p[pads[1],2].mean()-2))).square()
            # Keep the dorsal index and nails below the top attachment.
            loss+=8*fn.relu(sections[:,11:14,:,2].amax((1,2))-F['z1']*1000+2.).square()
        mag=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999))
        loss+=18000*fn.relu(mag-cap).square().sum((1,2))+27*dig.square().sum((1,2,3))+15*wrv.square().sum(1)+.3*offset.square().sum(1)
        opt.zero_grad();loss.mean().backward();opt.step()
        if it in [280,425,510]:opt.param_groups[0]['lr']*=.45
    P,Q,Y,rel=pose();dest=HERE/k;dest.mkdir(exist_ok=True);np.savez_compressed(dest/'bank.npz',wrist=Q.detach().cpu(),pos=Y.detach().cpu(),digits=rel.detach().cpu(),targets=targets,parameters=bank,loss=loss.detach().cpu())
    print(k,'before',summary(c,p),'fit',summary(c,P[loss.argmin()].detach().cpu().numpy()),flush=True)
if __name__=='__main__':
    for k in jobs:fit(k)

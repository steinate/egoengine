"""Let individual finger joints absorb small recorded pose impulses while smoothing the wrist."""
import sys
jobs=sys.argv[1:]
from plan import *
from fit_handle import t,torch,rot,fn
from accel import get
def solve(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);b,e=c['b'],c['e'];fr=np.arange(b,e);w=c['wr'];sk=c['sk'];s=c['s'];js=c['js'];T=c['T'];F=c['F'];W=g[:,w];q0=W[:,:3,3];filtered=gaussian_filter1d(q0,2.7,axis=0,mode='nearest');frot=average_rotation(W[:,:3,:3],2.7)
    mask=ease(np.minimum(fr-b,e-1-fr)/8)
    # Smooth within the measured material tolerance of the hand. Filter only the loaded phase.
    delta=filtered[fr]-q0[fr];delta*=np.minimum(1,.0050/np.maximum(1e-8,np.linalg.norm(delta,axis=1)))[:,None]
    goal=W[fr].copy();goal[:,:3,3]+=delta*mask[:,None];goal[:,:3,:3]=mix(goal[:,:3,:3],frot[fr],mask*.8)
    base=x[fr].copy();fl=js.ravel();ref=t(base[:,fl,:3,:3]).reshape(len(fr),5,3,3,3);tr=t(base[:,fl,:3,3]).reshape(len(fr),5,3,3);trans=np.linalg.inv(W[fr])[:,None]@g[fr][:,sk.bones];O=c['O'][fr];moved=np.linalg.solve(O,goal);rg=t(moved[:,:3,:3]);pos=t(moved[:,:3,3]*1000)
    skin=np.stack([sk.points(g[f]) for f in fr]);p=np.einsum('nvi,nij->nvj',skin-O[:,None,:3,3]*1000,O[:,:3,:3]);mid=len(fr)//2;gr=c['pads'];ids=[];want=[];weights=[];cn=F['centers'][abs(F['z']*1000-c['mid']).argmin()]*1000
    for j,ii in enumerate(gr):
        # Fix in-material contact near the actual finger patches, not just a geometric bone tip.
        q=(skin[mid,ii]*.001-T[fr[mid],:3,3])@T[fr[mid],:3,:3];ds=c['tree'].compute_distance(tensor(q),nthreads=1).numpy()
        idx=ii[np.argsort(ds)[:14]];ids.extend(idx);weights.extend([1.0]*len(idx))
    # Middle and proximal skin samples keep phalanges curved toward their own finger lanes.
    for j in [*js[:,1],*js[:,0]]:
        dom=sk.bones[sk.coeff[:,:,3].argmax(1)];idx=np.flatnonzero(dom==j)[::6];ids.extend(idx);weights.extend([.08]*len(idx))
    ids=np.array(ids);coef=t(sk.coef[ids]);gbase=t(trans[:,:,:3]);target=t(p[:,ids]);weight=t(weights)[None,:,None];rest=t(prior['rest'][js,:3,:3]);cap=t(np.deg2rad([limits(names[j])[0]-.4 for j in fl]).reshape(5,3))
    angles=torch.zeros((len(fr),5,3,3),device='cuda',requires_grad=True);opt=torch.optim.Adam([angles],lr=.008);ww=t(mask)[:,None,None,None]
    def calc():
        rel=ref@rot(ww*angles);Q=torch.eye(3,device='cuda').expand(len(fr),5,3,3);P=torch.zeros((len(fr),5,3),device='cuda');bones={}
        for i in range(3):
            P=P+(Q@tr[:,:,i,:,None]).squeeze(-1);Q=Q@rel[:,:,i]
            for j,ch in enumerate(js):bones[ch[i]]=torch.cat([Q[:,j],P[:,j,:,None]],-1)
        bm=torch.stack([bones[n] if n in bones else gbase[:,j] for j,n in enumerate(sk.bones)],1);pts=(coef@bm.transpose(-1,-2).reshape(len(fr),-1,3)*1000)@rg.transpose(-1,-2)+pos[:,None];return pts,rel
    for i in range(280):
        pts,rel=calc();dd=(pts-target)*weight;loss=dd.square().mean()+.35*dd.square().mean(-1).amax(1).mean()+12*angles.square().mean()+8*angles.diff(dim=0).square().mean()+25*angles.diff(n=2,dim=0).square().mean()
        mag=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@rel,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999));loss+=1800*fn.relu(mag-cap).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if i in [130,220]:opt.param_groups[0]['lr']*=.4
    refrot=calc()[1].detach().cpu().numpy().reshape(len(fr),15,3,3);final=base.copy()
    def attempt(alpha):
        y=base.copy();dest=W[fr].copy();dest[:,:3,3]+=(goal[:,:3,3]-dest[:,:3,3])*alpha[:,None];dest[:,:3,:3]=mix(dest[:,:3,:3],goal[:,:3,:3],alpha)
        realize(y,g[fr],s,dest);A=base[:,fl,:3,:3];y[:,fl,:3,:3]=mix(A.reshape(-1,3,3),refrot.reshape(-1,3,3),np.repeat(alpha,15)).reshape(A.shape);y[alpha==0]=base[alpha==0];return y
    alpha=np.ones(len(fr));from scipy.ndimage import minimum_filter1d
    for step in range(7):
        y=attempt(alpha);gg=fk(y,prior['parents'],z['world_transform']);bad=[]
        for ix,(f,m) in enumerate(zip(fr,gg)):
            if alpha[ix]==0:bad.append(False);continue
            pt=sk.points(m);row=sample(c,pt,f);ok=not crossings(pt,sk,m,s) and contact(pt,sk,c['tree'],np.linalg.inv(T[f]),'opposition')[0] and row[5]>0 and (row[6:]>0).sum()>=3 and min(row[:3])>=8 and (not c['water'] or row[4]>0)
            pp=material(c,f,pt);iz=np.searchsorted(F['z']*1000,pp[:,2]).clip(0,len(F['z'])-1)
            if ok:
                if 'grid' in F:
                    from handle import gap
                    ok=gap(pp,F).min()>-3.1
                else:ok=np.min(np.linalg.norm(pp[:,:2]-F['centers'][iz]*1000,axis=1)-F['r'][iz]*1000)>-3.1
            bad.append(not bool(ok))
        if not any(bad):break
        bad=np.array(bad);scaled=alpha.copy();scaled[bad]*=.53 if step<4 else 0.;alpha=np.minimum(alpha,minimum_filter1d(scaled,3))
    y=attempt(alpha);x[fr]=y;np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),finger_compliance_fraction=float(np.mean(alpha)),world_motion_after=get(c,dict(z,local=x)),smoothness_after=movement(c,x));(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['finger_compliance_fraction'],cfg['world_motion_after']['Hand'],flush=True)
for k in jobs:solve(k)

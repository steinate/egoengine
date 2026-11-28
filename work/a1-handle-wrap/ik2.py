"""Fit the whole arm while preserving handle-relative wrist and distal finger opposition."""
import sys,os
requested=[k for k in sys.argv[1:] if k.startswith('pour_water')]
from bake import *
sys.path.append(str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'))
from fit_handle import torch,rot,t,fn
from scipy.ndimage import gaussian_filter1d
v=os.getenv('HANDLE_VARIANT','handle_power')
def arm(x,g,prior,side,frames,goal,weight,sequence):
    ids=[names.index(side+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
    parent=t(g[frames,prior['parents'][ids[0]],:3,:3]);anc=t(g[frames,ids[0],:3,3]);orig=t(x[frames][:,ids,:3,:3]);off=t(x[frames][:,ids[1:]][...,:3,3]);rest=t(prior['rest'][ids,:3,:3]);ref=t(goal);q=torch.zeros((*ref.shape[:2],3,3),device='cuda',requires_grad=True);active=t(weight)[None,:,None,None];opt=torch.optim.Adam([q],lr=.017)
    # The wrist is oriented in closed form once the arm reaches the material target.
    def calc():
        lm=orig[:,:3]@rot(q*active);C=parent@lm[:,:,0];U=C@lm[:,:,1];F=U@lm[:,:,2]
        S=anc+(C@off[:,0,:,None]).squeeze(-1);E=S+(U@off[:,1,:,None]).squeeze(-1);P=E+(F@off[:,2,:,None]).squeeze(-1)
        hand=F.transpose(-1,-2)@ref[:,:,:3,:3];return torch.cat((lm,hand[:,:,None]),2),P,E
    elbow=t(g[frames,ids[2],:3,3]);caps=t(np.deg2rad([42.4,153.5,163.5,76.5]))
    for i in range(660 if sequence else 350):
        lm,P,E=calc();angles=torch.acos(((torch.diagonal(rest.transpose(-1,-2)@lm,dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-.999999,.999999))
        loss=((P-ref[:,:,:3,3])*1000).square().sum(-1).mean()+11000*fn.relu(angles-caps).square().sum(-1).mean()+3.0*q.square().mean()+.0015*((E-elbow)*1000).square().mean()
        if sequence:loss+=1800*q.diff(n=2,dim=1).square().mean()+15*q.diff(dim=1).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if i in ([335,490,585] if sequence else [180,270]):opt.param_groups[0]['lr']*=.4
    lm,P,E=calc();return lm.detach().cpu().numpy(),ids
def solve(k):
    c=context(k);z,G,wr,js,O,ev,sk,s=[c[n] for n in ('z','g','wr','js','O','ev','sk','s')];base=z['local'];N=len(base);b,e=ev['start'],ev['end_exclusive'];fr=np.arange(N);window=ease((fr-b+46)/44)*ease((e+36-fr)/36)
    banks=[np.load(here/k/n) for n in ['anatomical.npz','broad.npz','reachable.npz','candidates.npz']];C={n:np.concatenate([a[n][:,:10] if n=="targets" else a[n] for a in banks]) for n in banks[0].files};W=G[:,wr];goal=[]
    rest=prior['rest'][js,:3,:3];turns=R.from_matrix((rest.transpose(0,1,3,2)@C['finger']).reshape(-1,3,3)).as_rotvec().reshape(len(C['sets']),5,3,3)
    cap=np.deg2rad([limits(names[i])[0]-.35 for i in js.ravel()]).reshape(5,3)
    turns*=np.minimum(1,cap/np.maximum(1.e-8,np.linalg.norm(turns,axis=-1)))[...,None];C['finger']=rest@R.from_rotvec(turns.reshape(-1,3)).as_matrix().reshape(C['finger'].shape)
    for Q,p in zip(C['wrist_rot'],C['wrist_mm']):
        rel=np.eye(4);rel[:3,:3]=Q;rel[:3,3]=p*.001;delta=np.linalg.inv(W)@(O@rel);delta[e:]=delta[e-1];delta[:b]=delta[b]
        M=W@delta;M[:,:3,:3]=mix(W[:,:3,:3],M[:,:3,:3],window);M[:,:3,3]=W[:,:3,3]+(M[:,:3,3]-W[:,:3,3])*window[:,None];goal.append(M)
    goal=np.stack(goal)
    if s=='L':
        # Tilt the upper torso only where a fully extended arm would lose the handle.
        parent=names.index('Spine01');sh,el=[names.index(s+'_'+j) for j in ('Upperarm','Forearm')];S=G[:,sh,:3,3];E=G[:,el,:3,3];P=G[:,parent,:3,3];wpos=goal[:,:,:3,3].mean(0);reach=np.linalg.norm(S-E,axis=1)+np.linalg.norm(W[:,:3,3]-E,axis=1)
        aim=unit(wpos-S);offset=S-P;ax=unit(np.cross(offset,aim));lever=np.maximum(.12,(np.cross(ax,offset)*aim).sum(1));need=np.maximum(0,np.linalg.norm(wpos-S,axis=1)-reach+.025)
        vec=gaussian_filter1d(ax*np.minimum(.22,need/lever)[:,None]*window[:,None],5,axis=0,mode='nearest')
        base=base.copy();Q=R.from_rotvec(vec).as_matrix()@G[:,parent,:3,:3];base[:,parent,:3,:3]=G[:,prior['parents'][parent],:3,:3].transpose(0,2,1)@Q;G=fk(base,prior['parents'],z['world_transform'])
    sel=np.unique(np.r_[np.arange(b-40,b,3),np.arange(e,min(e+35,N),3),np.linspace(b,e-1,34).astype(int)])
    lm,ids=arm(base,G,prior,s,sel,goal[:,sel],window[sel],False)
    qa=Geometry(run,dict(specs[k]['input'],key=k));target=target_for(qa,ev,z);ranks=[]
    def metrics(x,ii,i,check):
        gs=fk(x,prior['parents'],z['world_transform']);metrics=[];cross=[];direct=[]
        for pos,f in enumerate(ii):
            p=sk.points(gs[pos]);cross.append(bool(crossings(p,sk,gs[pos],s)))
            if b<=f<e:
                metrics.append(measure((p-O[f,:3,3]*1000)@O[f,:3,:3],c))
                if check:direct.append(contact(p,sk,*target(f),'opposition')[0])
        return metrics,np.array(cross),direct
    for i in range(len(lm)):
        x=base[sel].copy();x[:,ids,:3,:3]=lm[i];fingers(x,js.ravel(),C['finger'][i].reshape(15,3,3),window[sel]);ms,cross,opp=metrics(x,sel,i,True);inside=(sel>=b)&(sel<e)
        palm=np.array([m['palm_mm2'] for m in ms]);inner=np.array([m['inner_digits'] for m in ms]);dep=max(m['penetration'] for m in ms)
        score=1000*cross[inside].sum()+.2*cross[~inside].sum()+60*np.mean(np.array(opp)==0)+180*np.mean(palm<9)+120*np.maximum(0,3-inner).mean()+8*max(0,dep-4)**2-.18*np.minimum(palm,220).mean()
        ranks.append((round(score,2),i,int(cross.sum()),int(cross[inside].sum()),int((np.array(opp)==0).sum()),round(palm.min(),1),round(inner.mean(),1),round(dep,1)))
    ranks.sort();print('rank',k,ranks[:5],flush=True);i=ranks[int(os.getenv('RANK','0'))][1];lm,ids=arm(base,G,prior,s,fr,goal[i:i+1],window,True)
    x=base.copy();x[:,ids,:3,:3]=lm[0];fingers(x,js.ravel(),C['finger'][i].reshape(15,3,3),window)
    dst=folder/v/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=x))
    cfg=read(folder/'handle_enclosure'/k/'config.json');cfg.update(candidate=i,rank=ranks,worker_sha256=sha(dst/'worker.npz'),wrist_ref_rotation=C['wrist_rot'][i].tolist(),wrist_ref_mm=C['wrist_mm'][i].tolist(),digit_rotations=C['finger'][i].tolist(),targets_mm=C['targets'][i].tolist(),arm_ik_sha256=sha(__file__))
    cfg.pop('shoulder_advance_deg',None);cfg['measurement'].pop('after',None);(dst/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__':
    for k in requested:solve(k)

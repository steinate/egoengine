"""Fit native Worker arm and finger rotations to material patches on moving conveyor objects."""
from pathlib import Path
import sys,json,hashlib,shutil,os
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d
ROOT=Path(__file__).resolve().parent;RUN=ROOT.parent
args=sys.argv[1:];sys.argv=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=4']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True})
sys.path[:0]=[str(RUN/p) for p in ('a1-hoi-quality','a1-articulation','a1-layout','a1-worker-five')]
from quality import ArmSkin,Human,tensor,ARM_LOW,ARM_HIGH,FINGER_LOW,FINGER_HIGH
from solve_hoi import sdf
sys.path.insert(0,str(ROOT))
from geometry import *
from audit import audit
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def ease(x):
    t=np.clip(x,0,1);return t*t*(3-2*t)
def main(key):
    recipe=read(ROOT/'tasks.json')[key];h=Human();prior=np.load(RUN/'human41/output/worker-mocap-prior.npz')
    pub=RUN/'a1-camera-release/published'/key;default=read(pub/'config.json')['default_view'];meta=read(pub/default/'input.json')
    assert sha(meta['worker'])==meta['worker_sha256']
    previous=ROOT/'polished'/key
    data=dict(np.load(previous/'worker.npz'));local=data['local'];world=data['world_transform'];objects=RUN/'a1-hoi-quality'/key/'objects'
    fit=read(Path(meta['layout'])/'fit.json');table=np.array(fit['table_corners']);edges=table[[1,2]]-table[0];lens=np.linalg.norm(edges,axis=1)
    config=read(previous/'config.json')
    outdir=ROOT/'final'/key;outdir.mkdir(exist_ok=True,parents=True)
    for row in config['events']:
        b,e=row['start'],row['end_exclusive'];side=row['side'];obj=row['object']
        field=objects/obj/'field.npz';ss=RUN/'a1-slender-grip'/f'skin-{side}.npz'
        sk=Skin(ss,prior,side);g=fk(local,h.parents,world)
        T,sd=field_data(field);sup=field_data(objects/row['support']/'field.npz') if row.get('support') else None
        collision=[]
        for f in range(b):
            v=sk.points(g[f]);sdmin=sd((v-T[f,:3,3]*1000)@T[f,:3,:3]).min()
            if sup:
                st,ssdf=sup;sdmin=min(sdmin,ssdf((v-st[f,:3,3]*1000)@st[f,:3,:3]).min())
            xy=(v-table[0]*1000)@(edges/lens[:,None]).T
            floor=np.maximum(np.maximum(-xy,xy-lens*1000).max(1),v[:,2]-table[0,2]*1000).min()
            if min(sdmin,floor)<-.1:collision.append(f)
        if not collision:continue
        start=max(0,min(collision)-12);stop=min(b,max(collision)+18)
        row['approach_correction_window']=[start,stop]
        frames=np.arange(start,stop);ind=torch.as_tensor(frames,device='cuda');N=len(frames)
        def geom(name):
            z=np.load(objects/name/'field.npz');return (tensor(z['dist'])[None,None],tensor(z['lo']),tensor(z['hi']),tensor(z['T'][frames]))
        shape=geom(obj);support=geom(row['support']) if row.get('support') else None
        a=ArmSkin(h,side,local,world,False);qbase=a.params()[ind]
        coeff=np.zeros((len(sk.coeff),len(a.order),4),np.float32)
        for col,j in enumerate(sk.bones):coeff[:,a.ids[j]]=sk.coeff[:,col]
        coef=tensor(coeff.reshape(len(coeff),-1).T.copy());orig=a.basemat[ind];origR=orig[:,a.changed,:3,:3]@a.rotations(qbase).transpose(-1,-2)
        lo=tensor(np.r_[ARM_LOW,FINGER_LOW]);hi=tensor(np.r_[ARM_HIGH,FINGER_HIGH]);delta=torch.zeros_like(qbase,requires_grad=True)
        dlow=torch.minimum(lo-qbase,torch.zeros_like(qbase));dhi=torch.maximum(hi-qbase,torch.zeros_like(qbase))
        separation=torch.zeros((N,3,3),device='cuda',requires_grad=True)
        def points(q):
            m=orig.clone();m[:,a.changed,:3,:3]=origR@a.rotations(q);levels=[]
            for li,pi in zip(a.levelidx,a.pidx):levels.append((levels[-1][:,pi] if pi else a.world)@m[:,li])
            gg=torch.cat(levels,1);v=(gg[:,:,:3,:].transpose(1,2).reshape(N,3,-1)@coef).transpose(1,2)
            return v,gg
        origin=tensor(table[0]);axes=tensor(edges/lens[:,None]);length=tensor(lens)
        dd=[torch.as_tensor(np.unique(sk.faces[j]),device='cuda') for j in range(5)]
        wrist_id=a.ids[h.idx(side+'_Hand')]
        with torch.no_grad():
            origv,_=points(qbase);oldxyz=(origv-shape[3][:,None,:3,3])@shape[3][:,:3,:3]*1000
        baseline=origv.detach();opt=torch.optim.Adam([delta,separation],lr=.004)
        blend=tensor(np.minimum(ease((frames-start+1)/7),ease((stop-frames)/7)))[:,None]
        for it in range(650):
            opt.zero_grad();q=qbase+delta*blend;v,gg=points(q)
            ds=sdf(v,shape)*1000
            gaps=[ds]
            xy=(v-origin)@axes.T;outside=torch.maximum(-xy,xy-length).amax(-1)
            gaps.append(torch.maximum(outside,v[...,2]-origin[2])*1000)
            if support is not None:gaps.append(sdf(v,support)*1000)
            loss=.16*((v-baseline)*1000).square().mean()+delta.square().mean()
            for gap in gaps:
                pp=(.35-gap.amin(1)).relu()
                loss+=38*pp.square().mean()+.6*pp.amax().square()
            for j in (1,2,3):
                js=[a.ids[h.idx(side+'_'+h.fingers[k]+'1')] for k in (j,j+1)]
                direction=F.normalize(gg[:,js[0],:3,3]-gg[:,js[1],:3,3],dim=1)
                direction=F.normalize(direction+(gg[:,wrist_id,:3,:3]@separation[:,j-1,:,None]).squeeze(-1),dim=1)
                proj=lambda ids:((v[:,ids]-gg[:,None,wrist_id,:3,3])*direction[:,None]).sum(-1)*1000
                loss+=3*(proj(dd[j+1]).amax(1)-proj(dd[j]).amin(1)+.5).relu().square().mean()
            loss+=3500*(delta*blend).diff(dim=0).square().mean()+2000*(delta*blend).diff(n=2,dim=0).square().mean()
            loss.backward();opt.step()
            with torch.no_grad():delta.copy_(torch.maximum(dlow,torch.minimum(dhi,delta)).clamp(-.27,.27))
            if it in (350,510,590):
                for group in opt.param_groups:group['lr']*=.48
        with torch.no_grad():local[frames[:,None],a.js,:3,:3]=(origR@a.rotations(qbase+delta*blend)).cpu().numpy()
        print(key,side,'approach corrected',start,stop,flush=True)
    config['approach_solver_sha256']=sha(__file__)
    np.savez_compressed(outdir/'worker.npz',**data);config['worker_sha256']=sha(outdir/'worker.npz');write(outdir/'config.json',config)
    for view in [default,'front']:
        dest=outdir/view;dest.mkdir(exist_ok=True);src=pub/view
        m=read(src/'input.json');assert m['worker_sha256']==config['source_worker_sha256']
        m.update(worker=str(outdir/'worker.npz'),worker_sha256=config['worker_sha256']);write(dest/'input.json',m);shutil.copyfile(src/'extrinsics.npz',dest/'extrinsics.npz')
if __name__=='__main__':
    for name in args:main(name)
    sys.stdout.flush();os._exit(0)

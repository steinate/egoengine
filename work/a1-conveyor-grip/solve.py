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
    data=dict(np.load(meta['worker']));local=data['local'];world=data['world_transform'];objects=RUN/'a1-hoi-quality'/key/'objects'
    fit=read(Path(meta['layout'])/'fit.json');table=np.array(fit['table_corners']);edges=table[[1,2]]-table[0];lens=np.linalg.norm(edges,axis=1)
    config=dict(key=key,source_worker_sha256=meta['worker_sha256'],solver_sha256=sha(__file__),geometry_sha256=sha(ROOT/'geometry.py'),recipe=recipe,events=[])
    outdir=ROOT/'fitted'/key;outdir.mkdir(exist_ok=True,parents=True)
    for row in recipe['events']:
        b,e=row['start'],row['end_exclusive'];side=row['side'];obj=row['object'];isbag=row['kind']=='wrap'
        field=objects/obj/'field.npz';ss=RUN/'a1-slender-grip'/f'skin-{side}.npz'
        sk=Skin(ss,prior,side);palm,pads,area=pad_geometry(prior,sk,ss,side);g=fk(local,h.parents,world)
        edge,out,tan,normal,basis,center,hull=make_edge(objects,row,g,sk,palm,pads)
        goals=[]
        for i,(depth,tangent) in enumerate(zip(row['depth_mm'],row['tangent_mm'])):
            loc=edge-depth*out+tangent*tan;sign=1 if i==0 else -1;goals.append(face_at(field,loc,normal,sign))
        if isbag:
            # Put the palm against the exposed seam; use two separate palmar contact patches.
            for along in (-16,9):
                loc=edge+along*tan+normal*2;goals.append(face_at(field,loc,out,1))
        start=max(0,b-36);frames=np.arange(start,e);ind=torch.as_tensor(frames,device='cuda');N=len(frames);indices=torch.arange(N,device='cuda')
        gain=ease((frames-start)/max(1,b-start));hold=tensor(gain)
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
        count=5 if isbag else 3
        parts=[torch.as_tensor(x,device='cuda') for x in pads[:count]]
        if isbag:parts.extend([torch.as_tensor(palm,device='cuda')]*2)
        dd=[torch.as_tensor(np.unique(sk.faces[j]),device='cuda') for j in range(5)]
        goals=np.array(goals)
        target=np.broadcast_to(goals,(N,)+goals.shape).copy()
        for j in range(len(goals)):
            target[:,j]+=(1-gain[:,None])*(out*65+(normal*(16 if j==0 else -10) if j<count else 0))
        targets=tensor(target);nv=tensor(normal);ov=tensor(out)
        wrist_id=a.ids[h.idx(side+'_Hand')]
        w_fit=tensor(.18+.82*gain)
        origin=tensor(table[0]);axes=tensor(edges/lens[:,None]);length=tensor(lens)
        with torch.no_grad():
            origv,_=points(qbase);oldxyz=(origv-shape[3][:,None,:3,3])@shape[3][:,:3,:3]*1000
        opt=torch.optim.Adam([delta,separation],lr=.012)
        steps=int(os.environ.get('CONVEYOR_STEPS','680'))
        for it in range(steps):
            opt.zero_grad();q=qbase+delta;v,gg=points(q)
            xyz=(v-shape[3][:,None,:3,3])@shape[3][:,:3,:3]*1000
            ds=sdf(v,shape)*1000
            pen=(-ds+.18).relu();mx=pen.amax(1)
            loss=6*mx.square().mean()+.14*mx.amax().square()+8*pen.square().mean()
            localpads=[]
            for j,ids in enumerate(parts):
                x=xyz[:,ids];diff=(x-targets[:,j,None]).norm(dim=-1)
                K=min(len(ids),9 if j>=count else 5)
                vv,ii=diff.topk(K,largest=False)
                weight=(3.5 if j==0 or j==1 else 1.4 if j<count else 2.8)
                loss+=weight*(vv.square().mean(1)*w_fit).mean()
                gaps=ds[:,ids].gather(1,ii);loss+=1.5*((gaps-.3).square().mean(1)*hold).mean()
                localpads.append(x[indices,ii[:,0]])
            if isbag:
                # Reward broad skin contact rather than a single penetrating pad point.
                for ids,wgt,n_near in [(parts[-1],2.2,38),*[(p,.7,12) for p in parts[:5]]]:
                    near=(ds[:,ids]-.35).abs().topk(min(n_near,len(ids)),largest=False).values
                    loss+=wgt*(near.square().mean(1)*hold).mean()
            # Minimize relative sliding of the same skin vertices during transport.
            body=xyz[:,torch.cat(parts[:count])];holdbody=body[b-start:]
            loss+=.9*holdbody.diff(dim=0).square().mean()
            if it>steps*.4:
                window=12
                loss+=.28*(holdbody[window:]-holdbody[:-window]).square().mean()
            for j in range(1,4):
                js=[a.ids[h.idx(side+'_'+h.fingers[k]+'1')] for k in (j,j+1)]
                direction=F.normalize(gg[:,js[0],:3,3]-gg[:,js[1],:3,3],dim=1)
                direction=F.normalize(direction+(gg[:,wrist_id,:3,:3]@separation[:,j-1,:,None]).squeeze(-1),dim=1)
                proj=lambda ids:((v[:,ids]-gg[:,None,wrist_id,:3,3])*direction[:,None]).sum(-1)*1000
                loss+=2.5*(proj(dd[j+1]).amax(1)-proj(dd[j]).amin(1)+1.0).relu().square().mean()
            xy=(v-origin)@axes.T;outside=torch.maximum(-xy,xy-length).amax(-1)
            ds_table=torch.maximum(outside,v[...,2]-origin[2])*1000;dp=(.5-ds_table.amin(1)).relu()
            loss+=9*dp.square().mean()+.2*dp.amax().square()
            if support is not None:
                ds_support=sdf(v,support)*1000;dp=(.4-ds_support.amin(1)).relu()
                loss+=8*dp.square().mean()+.18*dp.amax().square()
            loss+=1.8*delta.square().mean()+5000*delta[:,:9].diff(dim=0).square().mean()+450*delta[:,9:].diff(dim=0).square().mean()
            loss+=900*delta.diff(n=2,dim=0).square().mean()+.1*separation.square().mean()+60*(delta*(1-hold[:,None])).square().mean()
            speed=q[:,6:9].diff(dim=0).norm(dim=1);loss+=15000*(speed-.08).relu().square().mean()
            loss.backward();opt.step()
            with torch.no_grad():delta.copy_(torch.maximum(dlow,torch.minimum(dhi,delta)))
            if it in (int(steps*.58),int(steps*.82),int(steps*.94)):
                for group in opt.param_groups:group['lr']*=.5
        with torch.no_grad():
            blend=tensor(ease((frames-start)/16));new=qbase+delta*blend[:,None]
            local[frames[:,None],a.js,:3,:3]=(origR@a.rotations(new)).cpu().numpy()
        ev=dict(**row,point_edge_local_mm=edge.tolist(),outward_local=out.tolist(),tangent_local=tan.tolist(),thumb_face_normal=normal.tolist(),anchors_local_mm=goals.tolist(),field_sha256=sha(field),support_field_sha256=sha(objects/row['support']/'field.npz') if support else None,approach_start=start)
        config['events'].append(ev)
        print(key,side,'finished',flush=True)
    np.savez_compressed(outdir/'worker.npz',**data);config['worker_sha256']=sha(outdir/'worker.npz');write(outdir/'config.json',config)
    for view in [default,'front']:
        dest=outdir/view;dest.mkdir(exist_ok=True);src=pub/view
        m=read(src/'input.json');assert m['worker_sha256']==config['source_worker_sha256']
        m.update(worker=str(outdir/'worker.npz'),worker_sha256=config['worker_sha256']);write(dest/'input.json',m);shutil.copyfile(src/'extrinsics.npz',dest/'extrinsics.npz')
if __name__=='__main__':
    for name in args:main(name)
    sys.stdout.flush();os._exit(0)

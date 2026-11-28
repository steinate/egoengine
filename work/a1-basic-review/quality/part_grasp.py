"""Refit a recorded vessel grasp against solid convex parts, with gradual seating and release."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
from fit import HERE, LAYOUT, Human, ArmSkin, object_data, table_distance, read, write, tensor, project_params, sdf
from cup_search import ease, export_probe

CASES = {
    'bottle': ('pour_Baijiu_left_arm', 'liquors', 'pour_bottle-L-0'),
    'mug': ('hang_the_cup_on_rack_left_arm', 'oo3d_object1', 'hang_cup-L-0'),
}


def solid_grid(parts, T):
    # The hand cannot enter the sealed bottle. For the cup, union the collision
    # pieces individually so that the handle opening is still traversable.
    points = np.concatenate(parts)
    pitch = .00125
    lo, hi = points.min(0)-.04, points.max(0)+.04
    size = np.ceil((hi-lo)/pitch).astype(int)+1
    inside = np.zeros(size, bool)
    for piece in parts:
        start = np.maximum(0, np.floor((piece.min(0)-lo)/pitch).astype(int)-1)
        end = np.minimum(size, np.ceil((piece.max(0)-lo)/pitch).astype(int)+2)
        idx = tuple(slice(a,b) for a,b in zip(start,end))
        cells = np.indices(end-start).reshape(3,-1).T
        x = lo+(cells+start)*pitch
        faces = ConvexHull(piece).equations
        active = np.ones(len(x), bool)
        for normal in faces:
            active[active] = x[active] @ normal[:3] + normal[3] <= 0
        inside[idx] |= active.reshape(tuple(end-start))
    field = (distance_transform_edt(~inside)-distance_transform_edt(inside))*pitch
    return tensor(field.transpose(2,1,0).copy())[None,None],tensor(lo),tensor(lo+(size-1)*pitch),T


def run(case,trial,iterations,output=None):
    key,name,parent = CASES[case]
    dr=HERE/key
    prior=dr/'affordance'/parent
    probe=dict(np.load(prior/'probe.npz'))
    folder=(output/key if output else dr/'affordance')/('solid-'+case+'-'+str(trial))
    folder.mkdir(exist_ok=True,parents=True)
    seed=dict(np.load(dr/'worker.npz'))
    h=Human()
    arm=ArmSkin(h,'L',seed['local'],seed['world_transform'],True)
    src=dict(np.load(prior/'worker.npz'))
    source=ArmSkin(h,'L',src['local'],src['world_transform'],True)
    shapes=object_data(key)
    T=shapes[name][3]
    parts=[v for k,v in probe.items() if k.startswith('obj_')]
    shapes[name]=solid_grid(parts,T)
    b,e=int(probe['b']),int(probe['e'])
    m=len(T)
    ref=project_params(arm.params()).detach()
    q0=project_params(source.params()).detach()
    fit=read(LAYOUT/key/'fit.json')
    meta=read(prior/'targets.json')
    target=np.asarray(meta['points_object_m'])
    digits=meta['digits']
    # Source bottle lands only nine frames before the recording ends.
    leave=(e-5 if case=='bottle' else e-2)
    grid=np.unique(np.r_[np.arange(0,m,2),m-1,b,e-1,leave])
    ids=torch.as_tensor(grid,device=T.device)
    closed=ease((grid-b+12)/12)*(1-ease((grid-leave)/max(1,min(m-1-leave,12))))
    reach=ease((grid-b+52)/28)*(1-ease((grid-leave)/max(1,min(m-1-leave,27))))
    if case=='bottle':
        axis=T[0,2,:3].cpu().numpy()
        center=np.concatenate(parts).mean(0)
        normal=target-center
        normal-=np.outer(normal@axis,axis)
    else:
        # Verified mug asset: the handle spans the local YZ plane.
        extent=np.ptp(np.vstack([v for v in parts if v[:,2].min()>.033]),axis=0)
        axis=np.eye(3)[np.argmin(extent)]
        normal=(np.sign((target-target.mean(0))@axis)[:,None]*axis)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-8)
    # Move each digit to the outside of its patch before its final inward travel.
    width=(.025 if case=='bottle' else .017)
    gap=width*(1-closed)-.0015*closed
    goal=tensor(target[None]+normal[None]*gap[:,None,None]) @ T[ids,:3,:3].transpose(1,2)+T[ids,None,:3,3]
    blend=tensor(reach)[:,None]
    q=(ref[ids]+blend*(q0[ids]-ref[ids])).detach().requires_grad_(True)
    rng=np.random.default_rng(985+trial)
    before,_=arm.vertices(ids,coef=arm.coeff[:,:5])
    alpha=tensor(closed)
    dt=tensor(np.diff(grid))[:,None]
    opt=torch.optim.Adam([q],lr=.012)
    for it in range(iterations):
        if it in (int(.60*iterations),int(.85*iterations)):
            opt.param_groups[0]['lr']*=.45
        if it%35==0:
            # Re-mine the most penetrating vertices of every phalanx and sleeve.
            with torch.no_grad():
                witnesses=[]
                for chunk in range(0,len(ids),14):
                    sl=slice(chunk,chunk+14)
                    v,_=arm.vertices(ids[sl],q=project_params(q[sl]))
                    worst=torch.full(v.shape[:2],1.,device=T.device)
                    for field,lo,hi,mat in shapes.values():
                        worst=torch.minimum(worst,sdf(v,(field,lo,hi,mat[ids[sl]])))
                    worst=torch.minimum(worst,table_distance(v,fit))
                    witnesses.extend(worst.amin(0).cpu().numpy()[None])
                worst=np.min(witnesses,axis=0)
                take=np.unique(np.r_[np.arange(5),rng.choice(len(arm.dom),600,False),
                      np.concatenate([ix[np.argsort(worst[ix])[:22]] for j in np.unique(arm.dom) for ix in [np.flatnonzero(arm.dom==j)]])])
                coeff=arm.coeff[:,take].contiguous()
        params=project_params(q)
        v,_=arm.vertices(ids,q=params,coef=coeff)
        distance=(v[:,digits]-goal).square().sum(2)
        loss=100*(blend[:,0]*distance.mean(1)).mean()+16*((1-blend[:,0])*(v[:,:5]-before).square().sum(2).mean(1)).mean()
        for other,(field,lo,hi,mat) in shapes.items():
            gap=sdf(v,(field,lo,hi,mat[ids]))
            margin=.0055*(1-alpha)-.0014*alpha if other==name else .004+0*alpha
            pen=(margin[:,None]-gap).relu()
            loss+=2200*pen.amax(1).square().mean()+120*pen.topk(12,dim=1).values.square().mean()
        loss+=1100*(.0025-table_distance(v,fit)).relu().amax(1).square().mean()
        delta=params-ref[ids]
        vel=(params[1:]-params[:-1])/dt
        loss+=.00020*delta.square().mean()+.06*vel.square().mean()+.55*torch.diff(vel,dim=0).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            q.copy_(project_params(q))
    from scipy.interpolate import PchipInterpolator
    full=tensor(PchipInterpolator(grid,project_params(q.detach()).cpu().numpy(),axis=0)(np.arange(m)))
    local=seed['local'].copy()
    local[:,arm.js,:3,:3]=arm.rotations(project_params(full)).cpu().numpy()
    result={**seed,'local':local}
    np.savez_compressed(folder/'worker.npz',**result)
    export_probe(probe,h,result,None,folder/'probe.npz')
    write(folder/'fit.json',{'task':key,'family':meta['family'],'digits':digits,'points_object_m':target.tolist(),'contact':[b,e],'release_start':leave})
    print(folder,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=CASES);p.add_argument('--trial',type=int,default=0);p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--output',type=Path)
    a=p.parse_args();run(a.case,a.trial,a.iterations,a.output)

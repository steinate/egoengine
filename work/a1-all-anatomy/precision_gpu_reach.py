"""Global fixed-body reach fit using pinned DiffContact on native Worker skin.

Experimental: a constant, already checked hand shape is carried through one
grasp event. Shaft azimuth is a candidate freedom, NOT proof of no-slip contact.
Native all-frame mesh checks, passive-object tests and both views remain gates.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from contactopt_native import load


def rot(v):
    x,y,z=v.unbind(-1);o=torch.zeros_like(x)
    K=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(*v.shape[:-1],3,3)
    a=torch.linalg.vector_norm(v,dim=-1)
    return torch.eye(3,device=v.device)+torch.sinc(a/torch.pi)[...,None,None]*K+(.5*torch.sinc(a/(2*torch.pi))**2)[...,None,None]*(K@K)


def run(path):
    torch.set_num_threads(4);torch.manual_seed(48112)
    data=dict(np.load(path));device='cuda'
    T=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    dc,provenance=load();O=T(data['O']);N=len(O);K=8
    lateral=T(data['lateral']);forward=torch.linalg.cross(T([0,0,1]),lateral)
    side=1 if str(data['side'])=='R' else -1
    er=T(data['elbow_rest']);wr=T(data['wrist_rest']);M=T(data['M']);pivot=T(data['section']);axis=T(data['object_axis'])
    seedarm=T(data['arm_seed']);mid=T([79,0,0,0])
    candidate_bounds=[47,float(os.getenv('A1_CANDIDATE_FOREARM_DEG','48')),
                      float(os.getenv('A1_CANDIDATE_WRIST_FLEX_DEG','28')),
                      float(os.getenv('A1_CANDIDATE_WRIST_DEV_DEG','14'))]
    half=T(candidate_bounds)
    arm=torch.nn.Parameter(torch.atanh(((seedarm-mid)/half).clamp(-.98,.98))[None].repeat(K,1,1))
    az=torch.nn.Parameter(T(np.linspace(-1.0,1.0,K))[:,None].repeat(1,N))
    rolling=os.getenv('A1_ROLLING_PINCH')=='1'
    roll_limit=float(os.getenv('A1_PINCH_ROLL_LIMIT_DEG','60'))*np.pi/180 if rolling else 0.
    beta=torch.nn.Parameter(T(np.linspace(-.7,.7,K))[:,None].repeat(1,N))
    pinch_center=T(data['targets'][:2].mean(0))
    pinch_axis=T(data['targets'][0]-data['targets'][1]);pinch_axis=pinch_axis/torch.linalg.vector_norm(pinch_axis)
    camera_body=bool(data.get('camera_body',False))
    free_stance=os.getenv('A1_FREE_STANCE')=='1'
    initialS=T(data['fitted_shoulder'] if camera_body else data['shoulder'])
    # A free standing plane must not become a solution with the shoulders
    # underneath the tabletop. Preserve a natural vertical band around the
    # camera-aligned initial standing pose; horizontal placement remains free.
    stance_range=T([.30,.30,float(os.getenv('A1_STANCE_VERTICAL_RANGE_M','.04'))] if free_stance else [.02,.02,.015] if camera_body else [.50,.50,.12])
    azimuth_limit=.35 if camera_body else 2.95
    if os.getenv('A1_GRASP_AZIMUTH_DEG'):
        azimuth_limit=float(os.environ['A1_GRASP_AZIMUTH_DEG'])*np.pi/180
    s=torch.nn.Parameter(torch.zeros(K,3,device=device))
    # Preserve the independently validated pinch. Letting wrist orientation
    # drift relative to its position can move both pads away from a thin shaft.
    ori=torch.zeros(K,3,device=device);shift=torch.zeros(K,3,device=device)
    vertices=T(data['native_vertices']);obj=T(data['object_vertices']);normal=T(data['object_normals'])
    base=(M[:3,:3]@vertices.T).T+M[:3,3]
    # Explicit target contact subsets, derived from opposed affordance patches.
    pads=[]
    for j in range(len(data['targets'])):
        p=torch.as_tensor(data['pad_'+str(j)],device=device)
        d=torch.linalg.vector_norm(base[p]-T(data['targets'][j]),dim=-1)
        pads.append(p[d.argsort()[:12]])
    sample=torch.unique(torch.cat([torch.arange(0,len(vertices),5,device=device),*pads]))
    padidx=[torch.nonzero(torch.isin(sample,p)).flatten() for p in pads]
    obj=obj[::3];normal=normal[::3]

    def pose():
        p=mid+half*torch.tanh(arm);r=p*torch.pi/180
        ex=torch.zeros(K,N,3,device=device);ex[...,0]=r[...,0]
        ea=wr[:3,3]/torch.linalg.vector_norm(wr[:3,3])
        el=er[:3,:3]@rot(ex)@rot(ea*r[...,1,None])
        wx=torch.zeros_like(ex);wx[...,2]=r[...,2]
        wy=torch.zeros_like(ex);wy[...,0]=r[...,3]
        wrist=wr[:3,:3]@rot(wx)@rot(wy)
        R=rot(axis*(torch.tanh(az)*azimuth_limit)[...,None])
        B=rot(pinch_axis*(torch.tanh(beta)*roll_limit)[...,None])
        Q=R@B@rot(torch.tanh(ori)*.40)[:,None]@M[:3,:3]
        H=O[None,:,:3,:3]@Q
        U=H@wrist.transpose(-1,-2)@el.transpose(-1,-2)
        S=initialS+torch.tanh(s)*stance_range
        E=S[:,None]+(U@er[:3,3,None]).squeeze(-1)
        P=E+(U@el@wr[:3,3,None]).squeeze(-1)
        local=(B@(M[:3,3]+torch.tanh(shift)*.012-pinch_center)[:,None,:,None]).squeeze(-1)+pinch_center-pivot
        local=(R@local[...,None]).squeeze(-1)+pivot
        target=(O[None,:,:3,:3]@local[...,None]).squeeze(-1)+O[None,:,:3,3]
        actual=(O[None,:,:3,:3].transpose(-1,-2)@(P-O[None,:,:3,3])[...,None]).squeeze(-1)
        return p,R,Q,U,el,wrist,S,E,P,target,actual

    def losses(contact):
        p,R,Q,U,el,wrist,S,E,P,target,actual=pose()
        gap=torch.linalg.vector_norm(P-target,dim=-1)*1000
        reach=(gap.square().mean(1)+gap.amax(1).square()*.4)
        # Whole arm stays outside a conservative torso ellipsoid; elbow points
        # outward. These are screening constraints, not mesh collision proof.
        C=S-side*.185*lateral-T([0,0,.20])
        points=E[:,:,None]+torch.linspace(0,1,7,device=device)[None,None,:,None]*(P-E)[:,:,None]
        delta=points-C[:,None,None]
        scaled=torch.stack([delta@lateral/.18,delta@forward/.14,delta[...,2]/.27],-1)
        body=torch.relu(1.12-torch.linalg.vector_norm(scaled,dim=-1)).square().mean((1,2))*3000
        own=torch.relu(-.135-((P-S[:,None])@lateral)*side).square().mean(1)*2e5
        outward=torch.relu(-.005-((E-S[:,None])@lateral)*side).square().mean(1)*2e5
        raised=torch.relu(E[...,2]-torch.maximum(S[:,None,2],P[...,2])-.025).square().mean(1)*1e5
        if os.getenv('A1_REACH_ALIGNED_GRASP')=='1':
            raised=torch.relu(E[...,2]-torch.minimum(S[:,None,2],P[...,2])-.015).square().mean(1)*2e6
        smooth=torch.diff(U,dim=1).square().mean((1,2,3))*60+torch.diff(p,n=2,dim=1).square().mean((1,2))*.025
        smooth+=torch.diff(torch.tanh(az),n=2,dim=1).square().mean(1)*5
        smooth+=torch.diff(torch.tanh(beta),n=2,dim=1).square().mean(1)*5
        prior=torch.tanh(shift).square().mean(1)*.3+torch.tanh(ori).square().mean(1)*.2
        loss=reach+body+own+outward+raised+smooth+prior
        if camera_body:
            world=(O[None,:,None,:3,:3]@(Q[:,:,None]@vertices[sample][None,None,:,:,None])).squeeze(-1)+P[:,:,None]
            loss+=torch.relu(T(data['support_height'])+.0005-world[...,2]).square().mean((1,2))*2e6
        cc=torch.zeros(K,device=device)
        if contact:
            hand=(Q[:,:,None]@vertices[sample][None,None,:,:,None]).squeeze(-1)+actual[:,:,None]
            hv=hand.reshape(K*N,len(sample),3)
            ov=obj[None].expand(K*N,-1,-1);on=normal[None].expand_as(ov)
            _,ch=dc.calculate_contact_capsule(hv,torch.zeros_like(hv),ov,on,caps_bot=-.001)
            # The official asymmetric L1 missing-contact weighting, applied to
            # each intended pad separately so one digit cannot replace another.
            for ids in padidx:
                sub=1-ch[:,ids];cc+=(sub+2*torch.relu(sub)).abs().mean((1,2)).reshape(K,N).mean(1)*5
            pen=dc.calculate_penetration_cost(hv,torch.zeros_like(hv),ov,on,torch.zeros(K*N,device=device),0,allowable_pen=.001)
            cc+=pen.mean(1).reshape(K,N).mean(1)*600
            loss+=cc
        return loss,dict(gap=gap.amax(1),body=body,contact=cc)

    opt=torch.optim.Adam([arm,az,s,beta],lr=.025,amsgrad=True)
    best=None;bestloss=float('inf')
    for it in range(1801):
        if it==1500:
            polish=torch.optim.LBFGS([arm,az,s,beta],lr=.5,max_iter=400,
                                     tolerance_grad=1e-6,line_search_fn='strong_wolfe')
            def closure():
                polish.zero_grad();val=losses(False)[0].mean();val.backward();return val
            polish.step(closure)
            print('GLOBAL_REACH_POLISH',losses(False)[0].detach().cpu().tolist(),flush=True)
            opt=torch.optim.Adam([arm,az,s,beta],lr=.001,amsgrad=True)
        opt.zero_grad();loss,info=losses(it>=1500)
        loss.mean().backward();torch.nn.utils.clip_grad_norm_([arm,az,s,beta],100);opt.step()
        if it==1200:
            for group in opt.param_groups:group['lr']=.008
        if it%200==0 or it==1800:
            print(json.dumps(dict(iter=it,loss=loss.detach().cpu().tolist(),**{k:v.detach().cpu().tolist() for k,v in info.items()})),flush=True)
        if it>=1500 and loss.min().item()<bestloss:
            bestloss=loss.min().item();best=[v.detach().clone() for v in [arm,az,s,ori,shift,beta]]
    with torch.no_grad():
        for v,b in zip([arm,az,s,ori,shift,beta],best):v.copy_(b)
        loss,info=losses(True);p,R,Q,U,el,wrist,S,E,P,target,actual=pose()
        out={k:v.detach().cpu().numpy() for k,v in dict(loss=loss,arm=p,azimuth=torch.tanh(az)*azimuth_limit,
                 pad_roll=torch.tanh(beta)*roll_limit,Q=Q,U=U,el=el,wrist=wrist,S=S,E=E,P=P,target=target,actual=actual).items()}
    output=Path(path).with_name(Path(path).stem.replace('-torch-input','')+'-gpu-reach.npz')
    np.savez_compressed(output,**out,frames=data['frames'],input_sha256=__import__('hashlib').sha256(Path(path).read_bytes()).hexdigest(),
                        solver_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(dict(status='experimental_not_accepted',
        contactopt_commit=provenance['commit'],backend='unmodified DiffContact functions; exact Torch KNN adapter',
        learned_contact_network_used=False,mano_used=False,object_pose_optimized=False,
        candidate_arm_half_bounds=candidate_bounds,
        free_constant_body_placement=free_stance,
        grasp_azimuth_limit_rad=azimuth_limit,
        pinch_roll_limit_rad=roll_limit,
        initial_stance=data['fitted_shoulder'].tolist(),stance_range=stance_range.cpu().tolist(),
        elbow_below_hand_preference=os.getenv('A1_REACH_ALIGNED_GRASP')=='1',
        camera_extrinsics_optimized=False,
        loss=out['loss'].tolist(),wrist_gap_max_mm=np.linalg.norm(out['P']-out['target'],axis=-1).max(1).tolist())))
    print('SAVED',str(output),flush=True)


if __name__=='__main__':run(sys.argv[1])

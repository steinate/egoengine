"""Fit a fixed, upright stance subject to exact reach, then re-solve the arm to the recorded contact."""
from solver import schedule,steer
from fit_surface import *
def plan(k):
 row=next(r for r in rows if r['key']==k);v=row['recorded_view'];m=row['config']['views'][v]['input']
 cam=np.load(run/'a1-camera-release/published'/k/v/'extrinsics.npz');src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(g)
 eye=cam['T_world_from_camera_cv'][:,:3,3];looking=unit(cam['T_world_from_camera_cv'][:,:3,2]);head=g[:,:,:3,3][:,[names.index('L_Eye'),names.index('R_Eye')]].mean(1);ro=int(np.where(prior['parents']<0)[0][0]);opt=read(root/'options.json')
 regions={s:np.zeros(n) for s in 'LR'};probes={};wrist={}
 for e in row['config']['interaction_windows']:
    s=e['side'][0].upper();a=e.get('begin',e.get('start'));b=e.get('end',e.get('end_exclusive'));regions[s]=np.maximum(regions[s],schedule(n,a,b))
 if opt.get('full_reach'):
    for s in 'LR':
        if regions[s].any():regions[s][:]=1
 for s in 'LR':
    sh,el,wr=[names.index(s+'_'+part) for part in ('Upperarm','Forearm','Hand')];S,E,W=[g[:,i,:3,3] for i in (sh,el,wr)];fr=np.flatnonzero(regions[s]>.01)[::3];size=np.linalg.norm(S-E,axis=1)+np.linalg.norm(E-W,axis=1);probes[s]=(S,W,fr,size);wrist[s]=wr
 # Distances for the official optical centre and the proposed stance are logged even if no anatomical placement is possible.
 axis=looking.copy();axis[:,2]=0;axis=unit(axis);base=np.median(eye-head,axis=0)
 shifts=np.array([[xx,yy,zz] for xx in np.arange(-.22,.23,.025) for yy in np.arange(-.22,.23,.025) for zz in np.arange(-.16,.17,.025)])
 if v=='aligned':shifts=np.concatenate([shifts,np.linspace(0,1,30)[:,None]*base])
 if 'shift' in opt:shifts=np.array([opt['shift']])
 cost=0;reachcost=0;fr=np.arange(0,n,4);res=[]
 for s,(S,W,ix,size) in probes.items():
    if not len(ix):continue
    err=(np.linalg.norm(S[ix,None]+shifts[None]*regions[s][ix,None,None]-W[ix,None],axis=2)-size[ix,None]+.003).clip(0)
    reachcost+=np.max(err,axis=0)**2+np.mean(err**2,axis=0)
    ideal=np.linalg.norm(S[ix]+base-W[ix],axis=1)-size[ix];res.append([s,round(float(np.max(ideal)),3)])
 # The camera may clip the skin at any point along its forward rays, not just their centreline.
 for s,(S,W,ix,size) in probes.items():
    delta=S[fr,None]+shifts[None]-eye[fr,None];forward=(delta*looking[fr,None]).sum(2);lateral=np.linalg.norm(delta-forward[:,:,None]*looking[fr,None],axis=2)
    occl=(.125-lateral).clip(0)*(forward>-.035)*(forward<.30)
    cost+=5*np.percentile(occl,95,axis=0)**2
 desired=eye[fr]-.035*looking[fr];cost+=np.mean(np.linalg.norm(head[fr,None]+shifts[None]-desired[:,None],axis=2)**2,axis=0)+np.linalg.norm(shifts,axis=1)**2*.16+reachcost*10000
 delta=shifts[np.argmin(cost)]*opt.get('scale',1.);x[:,ro,:3,3]+=np.linalg.solve(z['world_transform'][:3,:3],delta);gg=fk(x,prior['parents'],z['world_transform'])
 targets=np.zeros((n,3));ct=np.zeros(n)
 for s in 'LR':
    wr=wrist[s];reach(x,gg,s,-delta*regions[s][:,None],g[:,wr,:3,:3]);targets+=g[:,wr,:3,3]*regions[s][:,None];ct+=regions[s]
 live=np.flatnonzero(ct);targets[live]/=ct[live,None]
 for j in range(3):targets[:,j]=np.interp(np.arange(n),live,targets[live,j])
 if opt.get('swivel'):
    gg=fk(x,prior['parents'],z['world_transform']);ranges=[(e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'))) for e in row['config']['interaction_windows']]
    for s in 'LR':steer(x,gg,s,targets,cam,ranges)
 rec=dict(fixed_root_translation_m=delta.tolist(),head_alignment_offset_m=base.tolist(),reach_excess_if_eyes_exactly_at_camera_m=res,source_camera=v,swivel=bool(opt.get('swivel')))
 write_task(row,src,read(src.with_name('config.json')),z,x,np.load(m['worker'])['local'],[rec],{'root_translation_m':delta});print(rec)
for k in jobs:plan(k)

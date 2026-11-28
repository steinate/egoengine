"""Keep the hand on its contact manifold and remove reach/withdrawal velocity discontinuities."""
import sys
jobs=sys.argv[1:]
from plan import *
from accel import get
def retime(x,c):
    b=c['b'];l=max(0,b-55);f=np.arange(l,b+1);src=x[f].copy();g=fk(src,prior['parents'],c['z']['world_transform']);w=g[:,c['wr']];sk=c['sk'];pads=np.stack([sk.points(m)[np.concatenate(c['pads'])] for m in g]);ds=np.linalg.norm(np.diff(pads,axis=0),axis=2).mean(1)
    arc=np.r_[0,np.cumsum(.35+gaussian_filter1d(ds,1.,mode='nearest'))];t=np.linspace(0,1,len(f));arc_t=np.interp((.16*t+.84*ease(t))*arc[-1],arc,np.arange(len(f)));ii=np.minimum(arc_t.astype(int),len(f)-2);weight=arc_t-ii;which=[names.index(c['s']+'_'+a) for a in ['Clavicle','Upperarm','Forearm','Hand']]+c['js'].ravel().tolist()
    for j in which:x[f,j,:3,:3]=mix(src[ii,j,:3,:3],src[ii+1,j,:3,:3],weight)
    return arc_t.tolist()
def smooth(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];g0=fk(x,prior['parents'],z['world_transform']);s=c['s'];b,e=c['b'],c['e'];world=z['world_transform'];w=c['wr'];N=len(g0);weight=ease((np.arange(N)-b+4)/4)*ease((e+3-np.arange(N))/4)
    if 'approach_clearance' in cfg:cfg['approach_arc_samples']=retime(x,c)
    g=fk(x,prior['parents'],world);W=g[:,w].copy();orig=W.copy()
    # Preserve material contacts during the hold. Filter free motion, with a
    # gradual transition and continuous end velocities at the two boundaries.
    sm=gaussian_filter1d(W[:,:3,3],2.4,axis=0,mode='nearest');rr=average_rotation(W[:,:3,:3],2.4)
    for bound,sign in [(b,-1),(e-1,1)]:
        # Extrapolate the robust one-sided held velocity into a short Hermite join.
        step=-sign;vel=np.median(np.diff(W[np.clip(bound+np.arange(0,6)*step,0,N-1),:3,3],axis=0),axis=0)*step
        length=min(18,b if sign<0 else N-e);idx=bound+sign*np.arange(1,length+1)
        if length<1:continue
        dest=idx[-1];t=np.arange(1,length+1)/length;v2=(sm[min(N-1,dest+1)]-sm[max(0,dest-1)])*.5
        sm[idx]=(2*t**3-3*t*t+1)[:,None]*W[bound,:3,3]+(t**3-2*t*t+t)[:,None]*vel*sign*length+(-2*t**3+3*t*t)[:,None]*sm[dest]+(t**3-t*t)[:,None]*v2*sign*length
        rr[idx]=mix(np.repeat(W[bound:bound+1,:3,:3],length,axis=0),np.repeat(rr[dest:dest+1],length,axis=0),ease(t))
    sm[b:e]=W[b:e,:3,3];rr[b:e]=W[b:e,:3,:3]
    # Submillimetre compliance reduces single-frame source jitter without moving the contact surface appreciably.
    eps=float(__import__('os').getenv('POUR_COMPLIANCE','0.45'))*.001
    diff=gaussian_filter1d(W[:,:3,3],1.6,axis=0,mode='nearest')-W[:,:3,3];sm[b:e]+=diff[b:e]*np.minimum(1,eps/np.maximum(1e-9,np.linalg.norm(diff[b:e],axis=1)))[:,None]
    if 'approach_clearance' in cfg:sm[:b]=W[:b,:3,3];rr[:b]=W[:b,:3,:3]
    W[:,:3,3]=sm;W[:,:3,:3]=rr
    sh,el,w=[names.index(s+'_'+a) for a in ('Upperarm','Forearm','Hand')];C=names.index(s+'_Clavicle')
    for j in [C,sh,el]:x[:,j,:3,:3]=average_rotation(x[:,j,:3,:3],2.8)
    ref=fk(x,prior['parents'],world);S,E,H=[ref[:,j,:3,3] for j in [sh,el,w]];a=np.linalg.norm(E-S,axis=1);bb=np.linalg.norm(H-E,axis=1);axis=unit(W[:,:3,3]-S)
    # Work in a filtered elbow plane (never use a frame-to-frame Euler branch).
    pole=g[:,el,:3,3]-S;pole-=axis*(pole*axis).sum(1,keepdims=True);pole=gaussian_filter1d(pole,3.5,axis=0,mode='nearest');pole=unit(pole-axis*(axis*pole).sum(1,keepdims=True))
    dist=np.clip(np.linalg.norm(W[:,:3,3]-S,axis=1),abs(a-bb)+1e-6,a+bb-1e-6);u=(a*a-bb*bb+dist*dist)/(2*dist)
    targetE=S+axis*u[:,None]+pole*np.sqrt(np.maximum(0,a*a-u*u))[:,None];targetH=S+axis*dist[:,None]
    U=turn(unit(E-S),unit(targetE-S))@ref[:,sh,:3,:3];F=turn(unit(H-E),unit(targetH-targetE))@ref[:,el,:3,:3]
    for j,parent,Q in [(sh,ref[:,prior['parents'][sh],:3,:3],U),(el,U,F),(w,F,W[:,:3,:3])]:x[:,j,:3,:3]=parent.transpose(0,2,1)@Q
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),world_motion_before=get(c,c['z']),world_motion_after=get(c,dict(z,local=x)),smoothness_after=movement(c,x),compliance_mm=eps*1000)
    (d/'config.json').write_text(json.dumps(cfg));print(k,cfg['world_motion_after']['Hand'],flush=True)
for k in jobs:smooth(k)

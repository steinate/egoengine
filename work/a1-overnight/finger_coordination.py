"""Fit and independently measure the four long fingers in the Worker's native flexion axes."""
import numpy as np
from scipy.spatial.transform import Rotation

LONG_FINGERS = ('Index', 'Mid', 'Ring', 'Pinky')
# Per-task review tolerances in degrees, for the load-bearing phase of a handle grasp.
# Thumb opposition is independent. Broad straight fingers during approach are permitted.
CUP_LIMITS = dict(neighbor_bend=25., isolated_extension=18., free_finger_min_bend=16.,
                  free_neighbor_bend=16., pip_dip_difference=28., hyperextension=4.)

def loss(q, torch, policy=CUP_LIMITS):
    digits=q[:,5:].reshape(-1,4,4)
    bend=digits[:,:,1:]
    curl=bend.mean(2)
    # Mirror correction was applied when q was built; the same positive flexion applies on each side.
    deg=np.pi/180
    def excess(value,limit):
        return torch.relu(value-limit*deg).square().flatten(1).sum(1)
    score=excess(curl.diff(dim=1).abs(),policy['neighbor_bend'])
    score+=excess(curl.mean(1,keepdim=True)-curl,policy['isolated_extension'])
    score+=excess(-curl[:,2:],-policy['free_finger_min_bend'])
    score+=excess((curl[:,3:4]-curl[:,2:3]).abs(),policy['free_neighbor_bend'])
    score+=.3*excess((bend[:,:,2]-.68*bend[:,:,1]).abs(),policy['pip_dip_difference'])
    score+=excess(-bend,-0.)
    return score

def angles(local,rest,names,side):
    indices=[names.index(side+'_'+d+str(i)) for d in LONG_FINGERS for i in (1,2,3)]
    rel=rest[indices,:3,:3].transpose(0,2,1)@local[:,indices,:3,:3]
    # For R_x(spread) R_z(flex), row zero gives the signed flexion without spread leakage.
    bend=np.rad2deg(np.arctan2(-rel[:,:,0,1],rel[:,:,0,0]))
    return (bend*(1 if side=='R' else -1)).reshape(len(local),4,3)

def audit(local,rest,names,side,begin,end,policy=CUP_LIMITS):
    b=angles(local,rest,names,side)[begin:end];c=b.mean(2)
    vals=dict(neighbor_bend=np.abs(np.diff(c,axis=1)).max(1),
              isolated_extension=(c.mean(1,keepdims=True)-c).max(1),
              free_finger_min_bend=c[:,2:].min(1),free_neighbor_bend=abs(c[:,3]-c[:,2]),
              pip_dip_difference=np.abs(b[:,:,2]-.68*b[:,:,1]).max(1),
              hyperextension=np.maximum(0.,-b.min((1,2))))
    violations=np.zeros(len(c),bool);worst={}
    for key,val in vals.items():
        minimum=key=='free_finger_min_bend'
        idx=int(np.argmin(val) if minimum else np.argmax(val))
        failed=val<policy[key] if minimum else val>policy[key]
        violations|=failed;worst[key]=dict(degrees=float(val[idx]),frame=begin+idx,frames_failed=int(failed.sum()))
    return dict(side=side,begin=begin,end_exclusive=end,limits=policy,failed_frames=int(violations.sum()),worst=worst)

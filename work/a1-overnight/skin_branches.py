"""Aggregate native skinning contributions under each moving joint for exact shoulder/elbow branch costs."""
import numpy as np

def descendant_groups(parents, upper, elbow, wrist):
    groups=[[],[]]
    for j in range(len(parents)):
        k=j
        while k>=0:
            if k==wrist:break
            if k in (upper,elbow):
                groups[int(k==elbow)].append(j)
                break
            k=int(parents[k])
    return groups

def aggregate_skin(coef, pose, joints, parent):
    weights=coef[:,joints,3].sum(1)
    global_sum=np.einsum('vjk,jck->vc',coef[:,joints,:],pose[joints,:3,:])
    local=(global_sum-weights[:,None]*pose[parent,:3,3])@pose[parent,:3,:3]
    return weights,global_sum,local

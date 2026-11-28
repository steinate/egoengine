"""Project native fingertip skin vertices without moving the simulation camera."""
import numpy as np

def native_tips(rig, matrices, side):
    names=list(rig['names']); arms=list(rig['arms']); vertices=rig['vertices']; weights=rig['weights']
    tips=[]
    for digit in ('thumb','index','middle','ring','pinky'):
        col=arms.index(names.index(f'{digit}_03_{side}'))
        candidates=np.flatnonzero(weights[:,col]>.90)
        dist=vertices[candidates]-rig['joints'][names.index(f'{digit}_end_{side}')]
        v=candidates[np.argmin(np.linalg.norm(dist,axis=1))]
        moved=matrices[:,:,:3,:]@np.r_[vertices[v],1.]
        tips.append(np.einsum('fbi,b->fi',moved,weights[v]))
    return np.stack(tips,axis=1)

def coverage(xyz, camera, K):
    cv=np.einsum('fij,fkj->fki',camera[:,:3,:3],xyz)+camera[:,None,:3,3]
    uv=cv[:,:,:2]/cv[:,:,2,None]*K[:,None,:2]+K[:,None,2:]
    visible=(cv[:,:,2]>0)&np.all((uv>=[6,6])&(uv<[634,354]),axis=2)
    return float(visible.all(axis=1).mean())

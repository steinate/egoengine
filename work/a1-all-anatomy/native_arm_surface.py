"""Exact native skin contraction onto the three moving arm transforms.

Twist bones and finger descendants cannot be treated as fixed world bones.
With descendant local transforms held fixed, their skin coefficients can be
contracted into the upper-arm, forearm and hand frames without approximation.
"""
import numpy as np


class NativeArmSurface:
    def __init__(self, matrix, parents, static_globals, roots):
        self.roots=list(roots)
        coeff=matrix.toarray().reshape(matrix.shape[0],len(parents),4)
        self.coeff=np.zeros((len(coeff),len(roots),4))
        self.constant=np.zeros((len(coeff),3))
        self.constant_weight=np.zeros(len(coeff))
        for bone in range(len(parents)):
            if not np.any(coeff[:,bone]):continue
            ancestor=bone
            while ancestor>=0 and ancestor not in roots:ancestor=parents[ancestor]
            if ancestor<0:
                self.constant+=coeff[:,bone]@static_globals[bone,:3,:].T
                self.constant_weight+=coeff[:,bone,3]
            else:
                relative=np.linalg.inv(static_globals[ancestor])@static_globals[bone]
                self.coeff[:,roots.index(ancestor)]+=coeff[:,bone]@relative.T
        expected=matrix@static_globals[:,:3,:].transpose(0,2,1).reshape(-1,3)
        actual=self.points(static_globals[None,roots,:3,:])[0]
        if np.max(abs(expected-actual))>1e-7:
            raise ValueError('Native skin contraction failed parity at reference pose')

    def points(self, transforms, world_shift=None):
        result=self.constant[None]+np.einsum('vbc,nbdc->nvd',self.coeff,transforms)
        if world_shift is not None:result+=self.constant_weight[None,:,None]*world_shift
        return result

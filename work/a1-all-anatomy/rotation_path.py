"""SO(3) interpolation with one continuous relative-quaternion branch in time."""
import numpy as np
from scipy.spatial.transform import Rotation


def sequence_slerp(source, target, amount):
    source,target=np.broadcast_arrays(source,target)
    relative=source.swapaxes(-1,-2)@target
    q=Rotation.from_matrix(relative.reshape(-1,3,3)).as_quat().reshape(relative.shape[:-2]+(4,))
    sign=np.ones(q.shape[:-1])
    sign[0]=np.where(q[0,...,3]<0,-1.,1.)
    sign[1:]=np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.)
    q=q*np.cumprod(sign,axis=0)[...,None]
    length=np.linalg.norm(q[...,:3],axis=-1,keepdims=True)
    angle=2*np.arctan2(length,q[...,3:])
    vector=q[...,:3]*angle/np.maximum(length,1e-12)
    vector=vector*amount
    R=Rotation.from_rotvec(vector.reshape(-1,3)).as_matrix().reshape(relative.shape)
    return source@R


def check_branch_crossing():
    # The half-way path must not jump from +90 to -90 when targets cross pi.
    target=Rotation.from_euler('z',np.linspace(175,185,101),degrees=True).as_matrix()
    source=np.broadcast_to(np.eye(3),target.shape)
    result=sequence_slerp(source,target,.5)
    step=Rotation.from_matrix(result[:-1].swapaxes(-1,-2)@result[1:]).magnitude()
    assert np.rad2deg(step).max()<.051
    assert np.allclose(sequence_slerp(source,target,0.),source,atol=1e-10)
    assert np.allclose(sequence_slerp(source,target,1.),target,atol=1e-10)


if __name__=='__main__':check_branch_crossing();print('Continuous 180-degree crossing and endpoint checks passed.')

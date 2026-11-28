"""Interpolate native joint DOFs instead of leaving the MCP hinge manifold."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interpolate_shapes(rest_shape, opened, closed, amount, side):
    alpha=np.asarray(amount).reshape(-1)
    assert np.all((alpha>=0)&(alpha<=1))
    delta0=np.swapaxes(rest_shape,-1,-2)@opened
    delta1=np.swapaxes(rest_shape,-1,-2)@closed
    result=np.empty((len(alpha),5,3,3,3))
    sign=1 if side=='R' else -1
    for digit in range(5):
        for segment in range(3):
            q0,q1=delta0[digit,segment],delta1[digit,segment]
            if digit==0:
                q=Slerp([0,1],Rotation.from_matrix(np.stack([q0,q1])))(alpha).as_matrix()
            elif segment==0:
                spread=np.array([np.arctan2(q[2,1],q[1,1]) for q in [q0,q1]])
                flex=np.array([np.arctan2(-q[0,1],q[0,0]) for q in [q0,q1]])
                angles=spread[0]+alpha*np.diff(spread)[0]
                x=Rotation.from_rotvec(angles[:,None]*[1,0,0]).as_matrix()
                angles=flex[0]+alpha*np.diff(flex)[0]
                q=x@Rotation.from_rotvec(angles[:,None]*[0,0,1]).as_matrix()
            else:
                angles=np.array([np.arctan2(q[1,0],q[0,0]) for q in [q0,q1]])
                theta=angles[0]+alpha*np.diff(angles)[0]
                q=Rotation.from_rotvec(theta[:,None]*[0,0,1]).as_matrix()
            result[:,digit,segment]=rest_shape[digit,segment]@q
    return result

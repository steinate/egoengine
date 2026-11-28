"""Allocate fingertip feedforward forces for the slice weight and its moment about the edge."""
import numpy as np
from scipy.optimize import minimize
def allocate(contact,normal,com,mg,load):
    # Five digit forces: soft preload, gravity compensation and a zero resultant moment.
    # Variables are thumb/finger forces on the food. No forces are applied to the object by the controller.
    N=np.tile(normal,(5,1));N[0]*=-1;w=np.array([1,.28,.33,.25,.14]);seed=N*(load*w[:,None])+mg[None]/5
    lever=contact-com
    def loss(y):
        f=y.reshape(5,3);normal_load=(f*N).sum(1);tang=f-normal_load[:,None]*N
        cone=np.maximum(0,np.linalg.norm(tang,axis=1)-.6*normal_load)
        return np.sum((f.sum(0)-mg)**2)*20+np.sum((np.cross(lever,f).sum(0)/.04)**2)*20+np.sum((f-seed)**2)*.08+20*np.sum(cone**2)+20*np.sum(np.minimum(normal_load,0)**2)
    return minimize(loss,seed.ravel(),method='BFGS',options={'maxiter':65,'gtol':1e-5}).x.reshape(5,3)

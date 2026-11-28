"""Conservative finite table-component proxies from the actual USD meshes.

Use exact Open3D triangle distances for acceptance. These tight component
boxes only supply cheap differentiable-ish optimization witnesses.
"""
import json
import numpy as np
from prepare import A


class NativeTable:
    def __init__(self,key):
        path=A/'affordance-review'/key/'table-probe.json'
        if not path.exists():raise FileNotFoundError('Actual table component receipt required: '+str(path))
        self.receipt=json.loads(path.read_text())
        self.lo=np.array([p['min'] for p in self.receipt['prims']])
        self.hi=np.array([p['max'] for p in self.receipt['prims']])
        self.center=(self.lo+self.hi)/2;self.half=(self.hi-self.lo)/2
        self.top=float(self.hi[:,2].max())

    def query(self,points):
        q=abs(np.asarray(points)[...,None,:]-self.center)-self.half
        sd=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)
        return sd.min(-1)

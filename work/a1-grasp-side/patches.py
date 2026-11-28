"""Pair opposing CAD surface normals and maintain native finger pads on those faces."""
from scipy.spatial import cKDTree
import numpy as np
class Patches:
 def __init__(self,tri,c,cloud,groups):
    self.c=c;nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);lens=np.linalg.norm(nn,axis=1);rng=np.random.default_rng(9);ids=rng.choice(len(tri),size=19000,p=lens/lens.sum());ab=rng.random((len(ids),2));ab[ab.sum(1)>1]=1-ab[ab.sum(1)>1];p=tri[ids,0]+(tri[ids,1]-tri[ids,0])*ab[:,:1]+(tri[ids,2]-tri[ids,0])*ab[:,1:];nn=nn[ids]/lens[ids,None];nn[((p-c)*nn).sum(1)<0]*=-1
    tac=cloud[::max(1,len(cloud)//14)];allpts=[tac[:,i[::4]] for i in groups];directions=np.concatenate([np.eye(3),-np.eye(3),rng.normal(size=(22,3))],0);score=np.inf
    for axis in directions:
        axis=axis/np.linalg.norm(axis);r=(p-c)@axis;proj=nn@axis;rad=max(.002,(np.quantile(r,.9)-np.quantile(r,.1))*.13)
        good=(proj>.78)&(r>rad);opp=(proj<-.78)&(r<-rad)
        if good.sum()<25 or opp.sum()<25:continue
        parts=[p[good]+.00065*nn[good],p[opp]+.00065*nn[opp]];trees=list(map(cKDTree,parts))
        dist=np.stack([trees[int(j>0)].query(v,1)[0].min(1) for j,v in enumerate(allpts)],1);val=np.mean(np.maximum(dist[:,0],dist[:,1:].min(1)))+.25*dist[:,0].max()
        if val<score:score=val;self.axis=axis;self.trees=trees;self.parts=parts
    print('CAD normals',self.axis.round(3),'initial mm',round(score*1000,2),flush=True)
 def assign(self,p,groups):
    chosen=[];points=[];cost=[]
    for j,gr in enumerate(groups):
        ds,ix=self.trees[int(j>0)].query(p[:,gr],k=1);rank=np.argpartition(ds,5,axis=1)[:,:6];n=np.arange(len(p))[:,None];chosen.append(gr[rank]);points.append(self.parts[int(j>0)][ix[n,rank]]);cost.append(ds[n,rank].mean(1))
    f=np.argmin(cost[1:],axis=0);n=np.arange(len(p));return np.concatenate([chosen[0],np.stack(chosen[1:],1)[n,f]],1),np.concatenate([points[0],np.stack(points[1:],1)[n,f]],1)

class LocalPatches:
 """Choose a close, opposed material-patch pair for each recorded hand pose."""
 def __init__(self,tri,c,cloud,groups):
    nn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ln=np.linalg.norm(nn,axis=1);rng=np.random.default_rng(32);i=rng.choice(len(tri),22000,p=ln/ln.sum());ab=rng.random((len(i),2));ab[ab.sum(1)>1]=1-ab[ab.sum(1)>1];p=tri[i,0]+(tri[i,1]-tri[i,0])*ab[:,:1]+(tri[i,2]-tri[i,0])*ab[:,1:];nr=nn[i]/ln[i,None];nr[((p-c)*nr).sum(1)<0]*=-1
    directions=np.concatenate([np.eye(3),-np.eye(3),rng.normal(size=(20,3))]);n=len(cloud);best=np.full(n,np.inf);self.out=np.zeros((n,12),int);self.targets=np.zeros((n,12,3));rows=np.arange(n)
    for axis in directions:
       axis=axis/np.linalg.norm(axis);proj=nr@axis;rel=(p-c)@axis;reg=[(proj>.80)&(rel>.0017),(proj<-.80)&(rel<-.0017)]
       if min(map(np.sum,reg))<16:continue
       trees=[cKDTree(p[mask]+nr[mask]*.0004) for mask in reg];ids=[];tar=[];err=[]
       for j,gr in enumerate(groups):
          gr=gr[::2];tr=trees[int(j>0)];ds,ix=tr.query(cloud[:,gr],k=1);rank=np.argsort(ds,axis=1)[:,:6];ids.append(gr[rank]);point=tr.data[ix[rows[:,None],rank]];tar.append(point);err.append(ds[rows[:,None],rank].mean(1))
       other=np.argmin(err[1:],axis=0);oi=np.stack(ids[1:],1)[rows,other];ot=np.stack(tar[1:],1)[rows,other];delta=tar[0].mean(1)-ot.mean(1)
       val=np.maximum(err[0],np.min(err[1:],axis=0))+.2*(err[0]+np.min(err[1:],axis=0))+.8*np.maximum(0,.005-delta@axis)
       take=val<best;best[take]=val[take];self.out[take]=np.concatenate([ids[0],oi],1)[take];self.targets[take]=np.concatenate([tar[0],ot],1)[take]

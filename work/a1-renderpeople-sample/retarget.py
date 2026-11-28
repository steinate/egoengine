"""Retarget an episode to the scan's native lengths and skin weights in metres."""
from pathlib import Path
import json, sys
import numpy as np


digits = dict(thumb="Thumb", index="Index", middle="Mid", ring="Ring", pinky="Pinky")

def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)

def unit(x):
    return x/np.maximum(norm(x),1e-12)

def apply(r,x):
    return (r @ x[...,None])[...,0]

def align(a,b):
    a,b=unit(a),unit(b)
    axis=np.cross(a,b)
    angle=np.arctan2(norm(axis),np.sum(a*b,axis=-1,keepdims=True))
    alternate=np.cross(a,np.eye(3)[np.argmin(abs(a),axis=-1)])
    v=unit(np.where((norm(axis)<1e-10)&(angle>1),alternate,axis))
    x,y,z=np.moveaxis(v,-1,0);o=np.zeros_like(x)
    skew=np.stack([o,-z,y,z,o,-x,-y,x,o],axis=-1).reshape(*v.shape[:-1],3,3)
    return np.eye(3)+np.sin(angle)[...,None]*skew+(1-np.cos(angle))[...,None]*(skew@skew)

def frame(longitudinal, lateral):
    x=unit(longitudinal);z=unit(np.cross(x,lateral));y=np.cross(z,x)
    return np.stack([x,y,z],axis=-1)

def globals_(local, parents, world):
    g=np.empty_like(local,dtype=float)
    for j,p in enumerate(parents):
        g[:,j]=(g[:,p] if p>=0 else world)@local[:,j]
    return g

def fit(source, motion, prior, skin_dir, out):
    a=np.load(source);m=np.load(motion);p=np.load(prior)
    ids=list(a['names']); names=[v.split('/')[-1] for v in p['names']]
    g=globals_(m['local'],p['parents'],m['world_transform'])
    rest=globals_(p['rest'][None],p['parents'],np.eye(4))[0]
    n=len(g);joints=a['joints'];V=a['vertices'];arms=a['arms'];weight=a['weights']
    transform=np.broadcast_to(np.eye(4),(n,len(arms),4,4)).copy()
    check={}
    def place(name,R,x):
        idx=ids.index(name); col=list(arms).index(idx);M=transform[:,col]
        M[:,:3,:3]=R*scale;M[:,:3,3]=x-apply(R,joints[idx]*scale)
    for s in ('l','r'):
        prefix=s.upper()+'_'
        N=lambda k:joints[ids.index(k+'_'+s)]
        W=lambda k:g[:,names.index(prefix+k),:3,3]
        B=lambda k:rest[names.index(prefix+k),:3,3]
        delta=lambda k:g[:,names.index(prefix+k),:3,:3]@rest[names.index(prefix+k),:3,:3].T
        palm=lambda at:frame(at('middle')-at('hand'),at('index')-at('pinky'))
        P=palm(lambda k:N(k+'_01') if k!='hand' else N(k))
        Q=palm(lambda k:W(digits[k]+'1') if k!='hand' else W('Hand'))
        neutral=palm(lambda k:B(digits[k]+'1') if k!='hand' else B('Hand'))
        palmR=Q@P.T
        scale=float(np.clip(norm(B('Index1')-B('Pinky1'))[0]/norm(N('index_01')-N('pinky_01'))[0],.94,1.08))
        offsets=[W('Hand')]+[W(k+'1')-apply(palmR,scale*(N(f+'_01')-N('hand'))) for f,k in digits.items()]
        wrist=np.mean(offsets,axis=0)
        skin=np.load(skin_dir/('skin-'+s.upper()+'.npz'))
        indices=skin['ids'][:5];wt=skin['weight'][:5];off=skin['offset'][:5]
        pads=((apply(g[:,indices,:3,:3],off)+g[:,indices][:,:,:,:3,3])*wt[None,:,:,None]).sum(2)
        tips={};centres=[];radii=[]
        for j,f in enumerate(digits):
            anchors=[N(f+'_'+('%02d'%i)) for i in (1,2,3)]
            last=list(arms).index(ids.index(f+'_03_'+s))
            candidates=np.flatnonzero(weight[:,last]>.90)
            tips[f]=candidates[np.argmin(norm(V[candidates]-N(f+'_end'))[:,0])]
            centres.append(pads[:,j]-apply(palmR,scale*(anchors[0]-N('hand'))))
            radii.append(scale*norm(np.diff([*anchors,V[tips[f]]],axis=0)).sum()*.985)
        # Translate the palm only as far as needed to make the pad targets reachable.
        centres=np.stack(centres,1);radii=np.array(radii)[None,:,None]
        for _ in range(32):
            diff=centres-wrist[:,None,:]
            excess=np.maximum(norm(diff)-radii,0)
            factors=excess**2
            wrist+=(unit(diff)*excess*factors).sum(1)/np.maximum(factors.sum(1),1e-16)*.72
        place('hand_'+s,palmR,wrist)
        shoulder=W('Upperarm'); axis=unit(wrist-shoulder)
        l1=scale*norm(N('lowerarm')-N('upperarm'))[0]
        l2=scale*norm(N('hand')-N('lowerarm'))[0]
        length=np.clip(norm(wrist-shoulder),abs(l1-l2)+.0001,l1+l2-.0001)
        shoulder=wrist-axis*length
        pole=W('Forearm')-shoulder; pole=unit(pole-axis*(pole*axis).sum(-1,keepdims=True))
        u=(l1*l1-l2*l2+length*length)/(2*length)
        elbow=shoulder+axis*u+pole*np.sqrt(np.maximum(l1*l1-u*u,0))
        for bone,child,ref,refchild,x,end in [('upperarm','lowerarm','Upperarm','Forearm',shoulder,elbow),('lowerarm','hand','Forearm','Hand',elbow,wrist)]:
            nv=N(child)-N(bone);wr=B(refchild)-B(ref)
            seed=delta(ref)@align(nv,wr)
            R=align(apply(seed,nv),end-x)@seed
            place(bone+'_'+s,R,x)
            twist=bone+'_twist'
            amount=np.clip(np.dot(N(twist)-N(bone),nv)/np.dot(nv,nv),0,1)
            place(twist+'_'+s,R,x+amount*(end-x))
        for j,(f,k) in enumerate(digits.items()):
            bones=[f+'_'+('%02d'%i) for i in (1,2,3)]
            tip=tips[f]
            anchors=np.array([N(x) for x in bones]+[V[tip]])
            lengths=norm(np.diff(anchors,axis=0))*scale
            base=wrist+apply(palmR,scale*(anchors[0]-N('hand')))
            goal=pads[:,j]
            nodes=np.stack([base,W(k+'2'),W(k+'3'),goal],1)
            for _ in range(48):
                nodes[:,3]=goal
                for i in (2,1,0):
                    nodes[:,i]=nodes[:,i+1]+unit(nodes[:,i]-nodes[:,i+1])*lengths[i]
                nodes[:,0]=base
                for i in range(3):
                    nodes[:,i+1]=nodes[:,i]+unit(nodes[:,i+1]-nodes[:,i])*lengths[i]
            for i,bone in enumerate(bones):
                ref=k+str(i+1);v=anchors[i+1]-anchors[i]
                neutral_axis=B(k+str(i+2))-B(ref) if i<2 else B(k+'3')-B(k+'2')
                seed=neutral@P.T
                seed=delta(ref)@align(seed@v,neutral_axis)@seed
                R=align(apply(seed,v),nodes[:,i+1]-nodes[:,i])@seed
                place(bone+'_'+s,R,nodes[:,i])
            check[s+'_'+f]=(tip,goal)
    assert np.isfinite(transform).all()
    errors={}
    for name,(v,target) in check.items():
        xyz=(apply(transform[:,:,:3,:3],V[v])+transform[:,:,:3,3])
        errors[name]=norm(np.sum(xyz*weight[v,:,None],1)-target)[:,0]*1000
    np.savez_compressed(out,matrices=transform.astype('f4'),**errors)
    print(out.name,'pad P95 mm',{k:round(float(np.percentile(v,95)),1) for k,v in errors.items()})
if __name__=='__main__':
    fit(*map(Path,sys.argv[1:]))

"""Allocate a gravity-supporting, preloaded squeeze over the fitted native contact patches."""
import sys
keys=[a for a in sys.argv[1:] if a.startswith('pour_water')]
from bake import *
from handle import surface,unit
from scipy.optimize import linprog
for k in keys:
    c=context(k);d=folder/v/k;sk=c['sk'];z=dict(np.load(d/'worker.npz'));gs=fk(z['local'],prior['parents'],z['world_transform']);b=c['b'];e=c['ev']['end_exclusive'];T=c['T'];tri=np.load(c['d']/'tri.npz')['tri']
    tr=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));groups=c['groups']+c['mid'];ids=np.unique(np.concatenate(groups));arr=[np.searchsorted(ids,i) for i in groups];bone_ids=[c['wr'],*c['js'][:,-1],*c['js'][1:,1]];pr=np.load(here/k/'probe.npz');vv=np.concatenate([pr[n] for n in pr.files if n.startswith('obj_')]);com=(vv.min(0)+vv.max(0))*.5
    normal_budgets=[18,15,10,10,8,6];theta=np.arange(8)*np.pi/4;outputs={names[j]:[] for j in bone_ids};solves=0
    for f in range(b,e):
        p=(sk.points(gs[f])[ids]*.001-T[f,:3,3])@T[f,:3,:3];res=tr.compute_closest_points(tensor(p),nthreads=1);cp=res['points'].numpy();dist=np.linalg.norm(p-cp,axis=1);pa=cp@T[b,:3,:3].T+T[b,:3,3];raw,band,rad=surface(pa*1000,c['F']);nn=res['primitive_normals'].numpy();orient=(nn@T[b,:3,:3].T)[:,:2];dot=(orient*rad).sum(1);nn[dot<0]*=-1;side=rad@c['inward'];good=band&(abs(raw)<2.5)&(dist<.0025)&(abs(dot)>.55)
        A=[];B=[];mats=[];locations=[]
        for j,ii in enumerate(arr):
            mask=good[ii].copy()
            if j==0:mask &= side[ii]<-.15
            if 2<=j<=5:mask &= side[ii]>.15
            sel=ii[mask]
            if len(sel)<3:continue
            i=sel[np.argmin(dist[sel])];n=-unit(nn[i]);u=unit(np.cross(n,np.eye(3)[np.argmin(abs(n))]));w=np.cross(n,u);ray=n+.6*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*w)
            A.extend(np.c_[ray,np.cross(cp[i]-com,ray)/.05]);B.extend([j]*8);mats.append(ray);locations.append((j,cp[i]))
        B=np.asarray(B);part=np.where(B<6,B,B-4);caps=np.array([part==j for j in range(6)]).astype(float);lb=np.array([3.,1.5,.5,.5,.4,.3]);eq=np.r_[T[f,:3,:3].T@[0.,0.,.25*9.81],[0.,0.,0.]]
        s=linprog(np.ones(len(B)),A_ub=np.r_[caps,-caps],b_ub=np.r_[normal_budgets,-lb],A_eq=np.array(A).T,b_eq=eq,bounds=(0,None),method='highs');forces=np.zeros((len(bone_ids),3))
        if s.success:
            solves+=1
            for t0,(j,pt) in enumerate(locations):forces[j]=T[f,:3,:3]@(s.x[t0*8:t0*8+8]@mats[t0])
        for j,force in zip(bone_ids,forces):outputs[names[j]].append(force)
    np.savez_compressed(here/k/'forces.npz',**{n:np.array(l) for n,l in outputs.items()},solved=solves,frames=e-b,worker_sha256=sha(d/'worker.npz'));print(k,solves,e-b)

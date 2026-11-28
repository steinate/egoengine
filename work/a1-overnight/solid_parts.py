"""Opposed support patches for recorded free objects, placed at a stable section and at reachable widths."""
import numpy as np
from scipy.spatial import cKDTree
from parts import surface_samples,unit
def shape_policy(task,obj,window):
    desc=window['grip']
    if any(t in desc for t in ('薄','托盘','托住盘边')):return 'thin'
    if any(t in desc for t in ('球形','圆柱','软管')):return 'round'
    if any(t in desc for t in ('方形','小盒')) or 'teaboxes' in task:return 'block'
    return 'object'

def support_part(k,obj,recipe,tri,up,pads,force_balance=False):
    x,n=surface_samples(tri,62000);up=unit(up);policy=shape_policy(k,obj,recipe);tree=cKDTree(x);center=np.median(x,axis=0)
    _,_,V=np.linalg.svd(x-center,full_matrices=False);extent=np.ptp(np.quantile((x-center)@V.T,[.005,.995],axis=0),axis=0)
    hand_axis=unit(pads[1]-pads[4]);hint=pads[:3].mean(0);base=unit(pads[0]-pads[1])
    if policy=='object' and extent.min()<.023 and extent.min()/extent.max()<.26:policy='thin'
    thin=policy=='thin'
    if thin:
        az=[V[2],-V[2]];des=unit(hint-center-V[2]*((hint-center)@V[2]))
    else:
        az=[q for q0 in V for q in (q0,-q0) if abs(q@up)<.85]
        h=base-up*(base@up);plane=unit(h) if np.linalg.norm(h)>.12 else unit(np.cross(up,np.eye(3)[np.abs(up).argmin()]))
        tx=unit(np.cross(up,plane));az+= [np.cos(theta)*plane+np.sin(theta)*tx for theta in np.linspace(-np.pi,np.pi,16,endpoint=False)]
    choices=[]
    for axis in az:
        side=unit(hand_axis-axis*(axis@hand_axis))
        if np.linalg.norm(side)<.9:continue
        depth=unit(np.cross(axis,side))
        # Prefer a reachable pair facing opposite normals. Scaling is measured from the original CAD.
        span=np.quantile((x-center)@side,[.03,.97]);count=4 if span[1]-span[0]>.055 else 3
        gap=min(.014,(span[1]-span[0])/(count+.5));spacing=np.array([.18,*np.linspace((count-2)*.5,-(count-2)*.5,count-1)])*gap
        for along in (-.12,.08,.28):
            core=center+side*(along*(span[1]-span[0]));D=x-core;ax=D@axis;dz=D@side;dd=D@depth
            if thin:
                radii=(x-center)@des;core=core+np.quantile(radii,.97)*.79*des
                D=x-core;ax=D@axis;dz=D@side;dd=D@depth
            pts=[];normals=[];problems=False
            for i,off in enumerate(spacing):
                face=axis if i==0 else -axis;face_sign=1 if i==0 else -1
                band=(abs(dz-off)<max(.004,gap*.62))&(abs(dd)<(.018 if thin else .030))
                if band.sum()<9:problems=True;break
                edge=np.quantile(face_sign*ax[band],.93);eligible=band&(face_sign*ax>edge-.003)&(np.abs(n@face)>.42)
                if not eligible.any():problems=True;break
                want=core+axis*(edge*face_sign)+side*off
                ix=np.argmin(np.where(eligible,np.linalg.norm(x-want,axis=1),np.inf))
                pts.append(x[ix]);normals.append(n[ix]*np.sign(n[ix]@face))
            if problems:continue
            pts=np.array(pts);width=np.linalg.norm(pts[0]-.5*(pts[1]+pts[2]))
            if width<.0012 or width>.105:continue
            cg=np.linalg.norm((pts.mean(0)-center)-axis*((pts.mean(0)-center)@axis))
            cost= .26*np.linalg.norm(pts.mean(0)-hint)+(.22 if thin else .7)*cg+.16*abs(width-(.008 if thin else .053))+.009*(1-axis@base)
            choices.append((cost,pts,np.array(normals),axis))
    if not choices:raise ValueError('No stable opposed surface section in native CAD span')
    if force_balance:
        from scipy.optimize import linprog
        com=(tri.reshape(-1,3).min(0)+tri.reshape(-1,3).max(0))/2
        scale=max(.005,np.linalg.norm(np.ptp(tri.reshape(-1,3),axis=0)))
        def force_cost(option):
            cost,pt,nr,_=option;axis=-nr;tang=np.cross(axis,np.eye(3)[np.abs(axis).argmin(1)])
            tang/=np.maximum(np.linalg.norm(tang,axis=1,keepdims=True),1e-9)
            theta=np.arange(8)*np.pi/4
            d=axis[:,None]+.45*(tang[:,None]*np.cos(theta)[None,:,None]+np.cross(axis,tang)[:,None]*np.sin(theta)[None,:,None])
            mat=np.column_stack((d.reshape(-1,3),np.cross((pt[:,None]-com)/scale,d).reshape(-1,3))).T
            lp=linprog(np.ones(mat.shape[1]),A_eq=mat,b_eq=np.r_[up,np.zeros(3)],bounds=(0,None),method='highs')
            return cost+.025*(min(lp.fun,50.) if lp.success else 60.)
        _,pts,normals,axis=min(choices,key=force_cost)
    else:_,pts,normals,axis=min(choices,key=lambda t:t[0])
    return dict(points=pts,normals=normals,digits=list(range(len(pts))),radial=axis,opening_radius_m=None,kind=policy,intent='load_surface',up=up)

"""Fit the two published knob demonstrations in the native Worker skeleton."""
from pathlib import Path
import json, sys, os
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-slender-grip'))
from audit import fk,Skin
sys.path.insert(0,str(HERE.parent/'a1-overnight'))
from finger_coordination import angles
A=Path.home()/'Documents/Codex/artifacts'
B=A/'a1-knob-anatomy'/os.environ.get('A1_FIT_RUN','');B.mkdir(parents=True,exist_ok=True)
rig=np.load(A/'a1-renderpeople-sample/prior.npz')
rest=rig['rest'];parents=rig['parents'];names=[n.split('/')[-1] for n in rig['names']]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def tr(x):return x.swapaxes(-1,-2)
def deg(x):return np.rad2deg(x)
def summary(x):
    return [round(float(v),2) for v in [x.min(),x.max()]]
def setup(s):
    side={'L':'left','R':'right'}[s];key=f'rotate_the_{side}_hearth_{side}_arm_clockwise'
    v={'L':'overnight_side_knob','R':'overnight_smooth_stove'}[s];source=A/'a1-overnight/media'/v/key
    z=dict(np.load(source/'worker.npz'));a={'L':128,'R':140}[s]
    ids=[names.index(s+'_'+n) for n in ('Upperarm','Forearm','Hand')]
    return key,source,z,a,ids
def baseline(s,z,a,ids):
    u,e,w=ids;x=z['local'];g=fk(x,parents,z['world_transform']);hp=g[:,w,:3,3];ep=g[:,e,:3,3];sp=g[:,u,:3,3]
    d=tr(rest[w,:3,:3])@x[:,w,:3,:3]
    hand=d[:,:,1];twist=deg(2*np.arctan2(R.from_matrix(d).as_quat()[:,1],R.from_matrix(d).as_quat()[:,3]));twist=(twist+180)%360-180
    fe=deg(np.arctan2(-hand[:,0]*(1 if s=='R' else -1),hand[:,1]))
    dev=deg(np.arcsin(np.clip(hand[:,2]*(1 if s=='R' else -1),-1,1)))
    elbow=deg(np.arccos(np.clip((unit(ep-sp)*unit(hp-ep)).sum(1),-1,1)))
    b=angles(x,rest,names,s);side=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])
    lateral=((ep-g[:,names.index('Spine02'),:3,3])*side).sum(1)*1000
    return dict(elbow_flex=summary(elbow),wrist_flex=summary(fe),wrist_dev=summary(dev),wrist_twist=summary(twist),hold_flex=summary(fe[a:]),hold_dev=summary(dev[a:]),hold_twist=summary(twist[a:]),elbow_lateral_range_mm=summary(lateral),elbow_lateral_peak_step_mm=round(float(abs(np.diff(lateral)).max()),2),hold_elbow_lateral_mm=summary(lateral[a:]),hold_reversal_travel_mm=round(float(np.abs(np.diff(lateral[a:])).sum()-abs(lateral[-1]-lateral[a])),2),elbow_peak_lateral_accel_mm_frame2=round(float(abs(np.diff(lateral,n=2)).max()),2),finger_hold_deg={d:[summary(v) for v in b[a:,i].T] for i,d in enumerate(['Index','Mid','Ring','Pinky'])},wrist_heights_m=summary(hp[:,2]),wrist_excursion_z_cm=round(float(100*(hp[:,2].max()-hp[a,2])),2))
if __name__=='__main__':
    for s in 'LR':
        k,src,z,a,ids=setup(s);print(s,json.dumps(baseline(s,z,a,ids)))

def axisrot(axis,angle):
    v=np.asarray(axis)*np.asarray(angle)[...,None]
    return R.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
def mv(mat,v):
    return (mat@np.asarray(v)[...,None])[...,0]
def basis(y,z):
    y=unit(y);x=unit(np.cross(y,z));return np.stack((x,y,np.cross(x,y)),axis=-1)
def ease(x):
    t=np.clip(x,0,1);return t**3*(10-15*t+6*t**2)
def relative_angles(mat):
    quat=R.from_matrix(mat).as_quat()
    twist=(deg(2*np.arctan2(quat[...,1],quat[...,3]))+180)%360-180
    return np.stack([deg(np.arctan2(-mat[...,0,1],mat[...,1,1])),deg(np.arcsin(np.clip(mat[...,2,1],-1,1))),twist],-1)
def arm(S,H,V,pole,s,ids):
    u,e,w=ids;A=rest[e,:3,3];D=rest[w,:3,3];l1=np.linalg.norm(A);l2=np.linalg.norm(D)
    line=unit(H-S);length=np.linalg.norm(H-S,axis=-1);d=np.clip(length,abs(l1-l2)+1e-5,l1+l2-1e-5)
    along=(l1*l1-l2*l2+d*d)/(2*d);radius=np.sqrt(np.maximum(0,l1*l1-along*along))
    offset=unit(pole-line*(line*pole).sum(-1,keepdims=True));elbow=S+line*along[:,None]+offset*radius[:,None]
    upper=unit(elbow-S);fore=unit(H-elbow)
    base=rest[e,:3,:3];localB=base@axisrot([1,0,0],np.deg2rad(70))@unit(D)
    U=basis(upper,fore)@basis(unit(A),localB).T
    localF=mv(tr(U@base),fore);angle=np.arctan2(localF[:,2],localF[:,1])-np.arctan2(D[2],D[1])
    E0=U@base@axisrot([1,0,0],angle)
    # Align the actual rest bone axes, including the skeleton's small bind-pose offsets.
    y=mv(E0,unit(D));cross=np.cross(y,fore)
    E0=axisrot(unit(cross),np.arctan2(np.linalg.norm(cross,axis=-1),(y*fore).sum(-1)))@E0
    rel=tr(E0)@V@rest[w,:3,:3].T;q=R.from_matrix(rel).as_quat()
    twist=(2*np.arctan2(q[:,:3]@unit(D),q[:,3])+np.pi)%(2*np.pi)-np.pi
    applied=np.clip(twist,-np.deg2rad(65),np.deg2rad(65))
    E=E0@axisrot(unit(D),applied)
    wr=tr(E)@V;angs=relative_angles(tr(rest[w,:3,:3])@wr)
    return U,E,wr,elbow,angs,deg(applied),deg(np.arccos(np.clip((upper*fore).sum(-1),-1,1))),length

def fit(s):
    from scipy.spatial import cKDTree
    from hashlib import sha256
    k,src,z,a,ids=setup(s);orig=z['local'].astype(float);x=orig.copy();world=z['world_transform'];u,e,w=ids
    parent=parents[u];side=1 if s=='R' else -1
    # Use one shoulder frame throughout, removing the prior per-frame clavicle branch switches.
    x[:,parent,:3,:3]=rest[parent,:3,:3]
    G=fk(x,parents,world);old=fk(orig,parents,world)
    shoulder=G[:,u,:3,3];C=G[:,parent,:3,:3]
    reg=np.load(A/'a1-overnight/registered_scene'/k/'registration.npz');T=reg['T'];tri=reg['tri']
    sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s)
    H0=np.linalg.inv(T[a])@old[a,w]; sample=np.unique(np.linspace(a,len(x)-1,13,dtype=int))
    # Fit the original thumb/index/middle distal contact patches on the moving part.
    pts=np.einsum('ij,ajk->aik',np.random.default_rng(17).dirichlet([1,1,1],(256,)),tri).reshape(-1,3)
    tree=cKDTree(pts);P0=sk.points(old[a])*.001
    local0=(P0-T[a,:3,3])@T[a,:3,:3]
    mirror=os.environ.get('A1_MIRROR_SEED','')
    if mirror:
        lk,lp,lz,la,li=setup('L');lz=dict(np.load(A/'a1-knob-anatomy/surface-final'/lk/'worker.npz'))
        lg=fk(lz['local'],parents,lz['world_transform']);lt=np.load(A/'a1-overnight/registered_scene'/lk/'registration.npz')
        hv=np.linalg.inv(lt['T'][la])@lg[la,li[-1]]
        def symbasis(reg,fr):
            V=reg['tri'].reshape(-1,3);up=unit(reg['T'][fr,2,:3])
            xy=V-(V@up)[:,None]*up;major=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
            if major@reg['T'][fr,0,:3]<0:major=-major
            return np.stack([major,np.cross(up,major),up],axis=1),(V.min(0)+V.max(0))/2
        Bl,cl=symbasis(lt,la);Br,cr=symbasis(reg,a)
        mir=Br@np.diag([-1,1,1])@Bl.T;D=np.diag([-1.,1.,1.])
        H0[:3,3]=cr+mir@(hv[:3,3]-cl);H0[:3,:3]=mir@hv[:3,:3]@D
        # Reflect the native left grasp into the congruent right-hand bone frames.
        for digit in ('Thumb','Index','Mid','Ring','Pinky'):
            for j in (1,2,3):
                rn=names.index('R_'+digit+str(j));ln=names.index('L_'+digit+str(j))
                orig[a,rn,:3,:3]=rest[rn,:3,:3]@D@tr(rest[ln,:3,:3])@lz['local'][la,ln,:3,:3]@D
        rel0=orig[a].copy();rel0[w]=H0
        gh=np.zeros_like(rel0);gh[w]=H0
        for j in range(w+1,max(sk.bones)+1):gh[j]=gh[parents[j]]@rel0[j]
        local0=sk.points(gh)*.001
    # Test both equivalent sides of the raised dial. Fit the actual surface after a half-turn.
    phi=float(os.environ.get('A1_KNOB_GRIP_DEG',0))
    axis=unit(T[a,2,:3]); rel=np.linalg.inv(T[a])@T[-1]
    rv=R.from_matrix(rel[:3,:3]).as_rotvec();axis=unit(rv)
    verts=tri.reshape(-1,3);center=np.linalg.lstsq(np.vstack([np.eye(3)-rel[:3,:3],axis]),np.r_[rel[:3,3],verts.mean(0)@axis],rcond=None)[0]
    base_turn=axisrot(axis,np.deg2rad(phi))
    patches=np.concatenate([ii[np.argsort(tree.query(local0[ii])[0])[:5]] for ii in sk.tip[:3]])
    local0=(local0-center)@base_turn.T+center
    H0[:3,3]=base_turn@(H0[:3,3]-center)+center
    H0[:3,:3]=base_turn@H0[:3,:3]
    cam=np.load(src/'tasks/extrinsics.npz')['T_world_from_camera_usd']
    camera=np.broadcast_to(cam,(len(x),4,4))[:,:3,3]
    targets=mv(T[:,:3,:3],local0[patches].mean(0))+T[:,:3,3]
    import igl,trimesh
    from scipy.ndimage import map_coordinates
    mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True)
    mesh.fix_normals(multibody=True)
    gridlo=mesh.vertices.min(0)-.009;step=.0007
    ns=np.ceil((mesh.vertices.max(0)+.009-gridlo)/step).astype(int)+1
    gridpts=gridlo+step*np.stack(np.meshgrid(*[np.arange(i) for i in ns],indexing='ij'),-1).reshape(-1,3)
    sdf=1000*igl.signed_distance(gridpts,mesh.vertices,mesh.faces,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0].reshape(ns)
    # Distal patches and digit skin near the moving knob, in object-local coordinates.
    near=np.flatnonzero(tree.query(local0)[0]<.048)[::2]
    nodes=np.unique(np.r_[near,*sk.tip[:3]])
    skincoef=sk.coef[nodes]
    sites=[np.flatnonzero(np.isin(nodes,ii)) for ii in sk.tip[:3]]
    boneids=[[names.index(s+'_'+d+str(i)) for i in (1,2,3)] for d in ('Index','Mid','Ring','Pinky')]
    ib=np.array(boneids);rs=rest[ib,:3,:3]; rx=np.array([1.,0,0]);rz=np.array([0.,0,1])
    f0=angles(orig,rest,names,s)[a]; spread0=deg(np.arctan2((tr(rs)@orig[a,ib,:3,:3])[:,0,2,1],(tr(rs)@orig[a,ib,:3,:3])[:,0,1,1]))
    thumb=[names.index(s+'_Thumb'+str(i)) for i in (1,2,3)]
    def posed(v):
        bend=v[12:24].reshape(4,3);spread=v[24:28]
        finger=rs@axisrot(rz,side*np.deg2rad(bend));finger[:,0]=rs[:,0]@axisrot(rx,np.deg2rad(spread))@axisrot(rz,side*np.deg2rad(bend[:,0]))
        shape=orig[a].copy();shape[ib,:3,:3]=finger
        shape[thumb[0],:3,:3]=orig[a,thumb[0],:3,:3]@R.from_rotvec(np.deg2rad(v[28:31])).as_matrix()
        trans=H0[:3,3]+v[3:6]*.001
        ori=H0[:3,:3]@R.from_rotvec(np.deg2rad(v[:3])).as_matrix()
        rel=shape.copy();rel[w]=np.eye(4);rel[w,:3,:3]=ori;rel[w,:3,3]=trans
        # Use only the distal patch skinning coefficients. The selected pads are hand-bound.
        gh=np.zeros_like(rel);gh[w]=rel[w]
        for j in range(w+1,max(sk.bones)+1):gh[j]=gh[parents[j]]@rel[j]
        pad=sk.coef[patches]@gh[sk.bones,:3,:].transpose(0,2,1).reshape(-1,3)
        segments=gh[ib,:3,3]
        last=segments[:,-1]+mv(gh[ib[:,-1],:3,:3],np.array([0.,.018,0.]))
        joints=np.concatenate((segments,last[:,None]),axis=1)
        centers=(joints[:,:-1,None]*(1-np.array([0,.33,.67,1.])[None,None,:,None])+joints[:,1:,None]*np.array([0,.33,.67,1.])[None,None,:,None]).reshape(4,-1,3)
        sep=np.linalg.norm(centers[1:,:,None]-centers[:-1,None,:],axis=3).min((1,2))*1000
        return shape,trans,ori,pad,sep,skincoef@gh[sk.bones,:3,:].transpose(0,2,1).reshape(-1,3)
    phase=np.clip((reg['q']-reg['q'][a])/(reg['q'][-1]-reg['q'][a]),0,1)
    def pole(v,ix,S,H):
        line=unit(H-S)
        down=np.broadcast_to([side*.45,-.22,-1.],line.shape)
        normal=unit(down-line*(line*down).sum(-1,keepdims=True))
        return mv(axisrot(line,side*(v[9]+v[31]*phase[ix])),normal)
    def posed_position(v):return H0[:3,3]+v[3:6]*.001
    def data(v,ix):
        shape,pos,ori,pad,sep,skin=posed(v);H=mv(T[ix,:3,:3],pos)+T[ix,:3,3];V=T[ix,:3,:3]@ori
        return arm(shoulder[ix]+v[6:9]*.001,H,V,pole(v,ix,shoulder[ix]+v[6:9]*.001,H),s,ids),pad,sep,skin
    target=np.array([[35,50,30],[36,48,28],[39,49,27],[37,46,25]])
    lo=[-155]*3+[-150]*3+[-80,-70,-60]+[-2.8,-1.2,-1.4]+[5,12,5]*4+[-10]*4+[-35]*3+[-1.8]*3
    hi=[155]*3+[150]*3+[80,4,30]+[2.8,1.,.25]+[68,83,62,78,85,65,82,85,65,87,85,65]+[10]*4+[35]*3+[1.8]*3
    init=np.clip(np.r_[np.zeros(9),.8,-.5,-.75,f0.ravel(),spread0,np.zeros(6)],np.array(lo)+.001,np.array(hi)-.001)
    old_cfg=B/k/'config.json'
    if old_cfg.exists():
        saved=json.loads(old_cfg.read_text())['objective_parameters']
        if len(saved)==len(init): init=np.clip(saved,np.array(lo)+.0001,np.array(hi)-.0001)
    def residual(v):
        (U,E,wr,el,ww,tw,ef,l),pad,sep,skin=data(v,sample);bend=v[12:24].reshape(4,3)
        coords=(skin-gridlo)/step;clip=np.clip(coords,0,ns-1)
        dist=map_coordinates(sdf,clip.T,order=1,mode='nearest')+1000*step*np.linalg.norm(coords-clip,axis=1)
        surf=np.r_[np.maximum(0,-np.sort(dist)[:8]-.65)*5,
                   *[(np.sort(dist[ii])[:4]+.28)*2 for ii in sites]]
        ray=unit(targets[sample]-camera[sample]); sh=shoulder[sample]+v[6:9]*.001
        end=mv(T[sample,:3,:3],posed_position(v))+T[sample,:3,3]
        probes=np.concatenate([el[:,None]+u0*(sh-el)[:,None] for u0 in (0,.35,.7)]+[el[:,None]+u0*(end-el)[:,None] for u0 in (.25,.5,.7,.83)],axis=1)
        dv=probes-camera[sample,None];pr=(dv*ray[:,None]).sum(-1);pr=np.minimum(np.maximum(0,pr),np.linalg.norm(targets[sample]-camera[sample],axis=1)[:,None])
        clearance=np.linalg.norm(dv-pr[:,:,None]*ray[:,None],axis=-1)
        camX=np.broadcast_to(cam,(len(x),4,4))[sample,:3,0]
        # Camera-horizontal hand access is measured about the actual opposed pads.
        approach_x=side*((end-targets[sample])*camX).sum(1)
        elbow_x=side*((el-targets[sample])*camX).sum(1)
        return np.concatenate([850*np.maximum(0,.064-approach_x),400*np.maximum(0,.105-elbow_x),660*np.maximum(0,[.09,.11,.12,.075,.066,.055,.035]-clearance).ravel(),np.maximum(0,np.array([18.,16.,14.])-sep)*4,surf,((pad-local0[patches])*430).ravel(),
           (np.maximum(0,abs(ww)-[24,10,6])*3.6).ravel(),(.07*ww).ravel(),
           .95*np.maximum(0,abs(tw)-48), .65*np.maximum(0,abs(ef-80)-44),
           3000*np.maximum(0,l-.50),v[6:9]*.011,v[:3]*.016,v[3:6]*.010,
           ((bend-target)*.040).ravel(),np.maximum(0,np.abs(np.diff(bend,axis=0))-23).ravel()*.1,
           .06*(bend[:,2]-.65*bend[:,1]),v[24:28]*.1,np.maximum(0,abs(np.diff(v[24:28]))-6)*.65,v[28:31]*.015,v[31:34]*.15,
           np.diff(el[:,0])*14])
    def jac(v):
        eps=2e-4
        return np.stack([(residual(v+d)-residual(v-d))/(2*eps) for d in eps*np.eye(len(v))],axis=1)
    result=least_squares(residual,init,jac=jac,bounds=(lo,hi),max_nfev=180,ftol=1e-6,x_scale='jac');v=result.x
    shape,pos,ori,pad,sep,skin=posed(v)
    anchor=mv(T[:,:3,:3],pos)+T[:,:3,3];orient=T[:,:3,:3]@ori
    shift=v[6:9]*.001
    root=int(np.flatnonzero(parents<0)[0]);x[:,root,:3,3]+=world[:3,:3].T@shift
    S=shoulder+shift
    # Precontact follows one smooth clearance arc from a relaxed bent arm to the knob.
    frac=ease(np.arange(len(x))/a)
    start=anchor[a]+np.array([side*.060,-.050,.055])
    H=start+frac[:,None]*(anchor[a]-start)
    H[:,2]+=.024*np.sin(np.pi*frac)
    H[a:]=anchor[a:]
    orient[:a]=orient[a]
    poles=pole(v,np.arange(len(x)),S,H)
    line=unit(H[a]-S[a]);poles[:a]=unit(poles[a]-line*(line@poles[a]))
    U,E,wr,el,ww,tw,ef,ll=arm(S,H,orient,poles,s,ids)
    # Carry the contact wrist angles back through approach, rotating at the forearm.
    base_e=E[:a]@axisrot(unit(rest[w,:3,3]),np.deg2rad(tw[a]-tw[:a]))
    E[:a]=base_e
    wr[:a]=wr[a]
    x[:,u,:3,:3]=tr(C)@U
    x[:,e,:3,:3]=tr(U)@E
    x[:,w,:3,:3]=wr
    # Blend the fingers into the solved shape before the start of rotation.
    for j in [*ib.flatten(),*thumb]:
        grasp=shape[j,:3,:3];startrot=rest[j,:3,:3]@R.from_rotvec(.54*R.from_matrix(tr(rest[j,:3,:3])@grasp).as_rotvec()).as_matrix()
        x[:,j,:3,:3]=Slerp([0.,1.],R.from_matrix([startrot,grasp]))(ease((np.arange(len(x))-.42*a)/(.58*a))).as_matrix()
    tw[:a]=tw[a]
    out=dict(z,local=x);G=fk(x,parents,world)
    diag=dict(before=baseline(s,z,a,ids),after=baseline(s,out,a,ids),forearm_twist_deg=summary(tw),max_wrist_position_error_mm=float(1000*np.max(np.linalg.norm(G[:,w,:3,3]-H,axis=-1))),hold_patch_motion_mm=summary(np.linalg.norm(pad-local0[patches],axis=1)*1000),held_patch_surface_mm=[summary(tree.query(sub)[0]*1000) for sub in pad.reshape(3,5,3)])
    dest=B/k;dest.mkdir(exist_ok=True);np.savez_compressed(dest/'worker.npz',**out)
    cfg=dict(task=k,side=s,source_sha256=sha256((src/'worker.npz').read_bytes()).hexdigest(),worker_sha256=sha256((dest/'worker.npz').read_bytes()).hexdigest(),parent=str(src),start=a,end_exclusive=len(x),objective_parameters=v.tolist(),stance_delta_m=shift.tolist(),diagnostics=diag)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2));print(s,json.dumps(diag),flush=True)
if __name__=='__main__' and '--fit' in sys.argv:
    for s in os.environ.get('A1_HANDS','LR'):fit(s)

"""Resolve pronation about the shaft as a redundant grasp DOF; check desk clearance on native skin."""
from template import *
from scipy.ndimage import minimum_filter1d
def solve(k,variant,release):
    seed=ROOT/variant/'final'/k;cfg=read(seed/'pinch.json');base,c,T,pts=geometry(k);s=c['side'];b,e=c['begin'],c['end'];h=Rig(RUN);d=dict(np.load(seed/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);js=[h.idx(s+'_'+j) for j in ('Clavicle','Upperarm','Forearm','Hand')];rest=h.rest[js,:3,:3];par=g[:,h.parents[js[0]]];link=l[:,js][:,:,:3,3];wrist=g[:,js[-1]];N=len(l);I=np.arange(N);H=np.array(cfg['canonical_hand_to_object']);tar=np.array(cfg['surface_targets_m']);center=shaft(pts,tar[:,1].mean())[0];off=H[:3,:3].T@(center-H[:3,3]);mix=ramp((I-b+36)/32)*ramp((e+38-I)/34);held=(I>=b)&(I<e)
    ideal=T@H;point=wrist[:,:3,3]+wrist[:,:3,:3]@off;goal=point*(1-mix[:,None])+(ideal[:,:3,3]+ideal[:,:3,:3]@off)*mix[:,None];target=exp(logrot(ideal[:,:3,:3]@wrist[:,:3,:3].transpose(0,2,1))*mix[:,None])@wrist[:,:3,:3];ys=T[:,:3,1];zfloor=read(RUN/'a1-layout'/k/'fit.json')['table_corners'][0][2]
    offs=[]
    for ts in np.array_split(I,35):
        skin=skin_points(RUN,s,g[ts],slice(None));offs.append(((skin-wrist[ts,None,:3,3])@wrist[ts,:3,:3]).astype('f'))
    cloud=np.concatenate(offs);highest=(((cloud@target.transpose(0,2,1))[:,:,2]).min(1)+goal[:,2]-(target@off)[:,2]);goal[:,2]+=np.maximum(zfloor+.001-highest,0)*(~held)
    rr=rest.transpose(0,2,1)@l[:,js,:3,:3];q=np.c_[euler(rr[:,0],'XZY')[:,:2],logrot(rr[:,1]),euler(rr[:,2],'XYZ')[:,:2],euler(rr[:,3],'YXZ'),np.zeros(N)]
    bone=h.rest[js[2],:3,3].copy();bone/=np.linalg.norm(bone);lo=np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41,-120])*D;hi=np.array([38,24,155,155,155,143,81,45,21,41,120])*D;eye=np.eye(11)
    def mats(q):return np.stack([axis(0,q[:,0])@axis(2,q[:,1]),exp(q[:,2:5]),axis(0,q[:,5])@axis(1,q[:,6]),axis(1,q[:,7])@axis(0,q[:,8])@axis(2,q[:,9])],1)
    def fk(q):
        m=mats(q);r=par[:,:3,:3];p=par[:,:3,3]
        for a in range(4):p=p+(r@link[:,a,:,None])[:,:,0];r=r@rest[a]@m[:,a]
        return p,r,m
    def err(q):
        p,r,m=fk(q);desired=exp(ys*(q[:,10]*mix)[:,None])@target
        sh=Rotation.from_matrix(m[:,1]).as_quat();tw=abs((2*np.arctan2(sh[:,:3]@bone,sh[:,3])+np.pi)%(2*np.pi)-np.pi)
        desk=zfloor+.00075-(p+(r@lowest[:,:,None])[:,:,0])[:,2]
        return np.c_[(p+r@off-goal)*(1.2+1.5*mix[:,None]),(r-desired).reshape(N,9)*.12,np.maximum(tw-89.5*D,0),np.maximum(np.linalg.norm(q[:,2:5],axis=1)-154.6*D,0),np.maximum(np.linalg.norm(q[:,:2],axis=1)-42.8*D,0),np.maximum(desk,0)*6.,q[:,10]*.0017]
    for it in range(125):
        if it%3==0:
            pp,rot,_=fk(q);row=np.einsum('nvi,ni->nv',cloud,rot[:,2,:]);lowest=cloud[I,row.argmin(1)]
        pr=gaussian_filter1d(q,2.8,axis=0,mode='nearest');v=err(q);jac=np.stack([(err(q+di*.00004)-v)/.00004 for di in eye],2);jt=jac.transpose(0,2,1);grad=(jt@v[:,:,None])[:,:,0]+.00065*(q-pr);mat=jt@jac+eye*.00069;block=((q<lo+.00004)&(grad>0))|((q>hi-.00004)&(grad<0));mat*=~(block[:,:,None]|block[:,None,:]);mat+=eye*block[:,None,:];dq=np.linalg.solve(mat,(-grad*~block)[:,:,None])[:,:,0];q=(q+.85*dq/np.maximum(1,abs(dq).max(1)/.17)[:,None]).clip(lo,hi)
    l[:,js,:3,:3]=rest@mats(q)
    # Smooth in anatomical coordinates, including transitions into the rest pose.
    for j in range(4):
        pass
    for it in range(16):
        ww=h.fk(l,d['world_transform'])[:,js[-1],:3,:3];ds=geo(ww[1:]@ww[:-1].transpose(0,2,1));span=geo(ww[15:]@ww[:-15].transpose(0,2,1));bad=np.r_[np.flatnonzero(ds>6.87)+.5,np.flatnonzero(span>71.5)+7.5]
        if not len(bad):break
        mask=np.exp(-.5*((I[:,None]-bad[None,:])/5.0)**2).max(1)
        q[:,:10]+=mask[:,None]*(gaussian_filter1d(q[:,:10],2.5,axis=0,mode='nearest')-q[:,:10]);l[:,js,:3,:3]=rest@mats(q)
    t=np.load(RUN/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);restore(h,l,s,set(np.flatnonzero((sc>h.cap+.03).any(1)))|{h.idx(n) for n,a in evaluate(h,l).items() if a['max_excess_deg']>.06})
    dst=ROOT/release/'final'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);cfg.update(free_roll_seed=variant,shaft_roll_rad=(q[:,10]*mix).tolist(),post_solver='free_roll.py',output_sha256=sha(dst/'worker.npz'));write(dst/'pinch.json',cfg)
if __name__=='__main__':solve(*sys.argv[1:4])

from choose import *
def templates(k,donor,variant):
 conf=read(ROOT/variant/'final'/donor/'pinch.json');s='R' if k.endswith('right_arm') else 'L';opp='L' if s=='R' else 'R';h=Rig(RUN);fingers=conf['digit_order'];H=np.array(conf['canonical_hand_to_object']);base,c,T,pts=geometry(k);recv=read(ROOT/'pinch/final'/k/'pinch.json');tar=np.array(conf['surface_targets_m']);anchor=shaft(pts,tar[:,1].mean())[0];targ_center=shaft(pts,np.mean(np.array(recv['surface_targets_m'])[:,1]))[0]
 def subject(key,side,fr=None):
    dd=np.load(ROOT/'pinch/final'/key/'worker.npz');ll=dd['local'][:1].copy();ids=[h.idx(side+'_'+n+str(t)) for n in fingers for t in (1,2,3)]
    if fr is not None:ll[:,ids,:3,:3]=fr
    A=ArmSkin(Human(),side,ll,dd['world_transform'],True);return A
 src=subject(donor,opp,conf['native_finger_rotations']);dst=subject(k,s);p0=src.params();p1=dst.params();p1[:,9:]=p0[:,9:]
 def marks(A,q,side):
    p,g=A.vertices(q=q);w=g[:,A.ids[A.js[3]]];loc=((p-w[:,None,:3,3])@w[:,:3,:3])[0].cpu().numpy();marks=[np.zeros(3)]
    for fn in fingers:
        for jj in range(1,4):marks.append(loc[A.dom==h.idx(side+'_'+fn+str(jj))].mean(0))
    return np.array(marks)
 ref=marks(src,p0,opp)@H[:3,:3].T+H[:3,3];reflect=np.diag([-1.,1,1]);desired=(ref-anchor)@reflect.T+targ_center;opts=[]
 for tx in [-1,1]:
    for ab in [-1,1]:
       q=p1.clone();q[:,9]*=tx;q[:,14::3]*=ab;S=marks(dst,q,s);u,_,v=np.linalg.svd((S-S.mean(0)).T@(desired-desired.mean(0)));sg=np.eye(3);sg[2,2]=np.linalg.det(v.T@u.T);R=v.T@sg@u.T;p=desired.mean(0)-R@S.mean(0);M=np.eye(4);M[:3,:3]=R;M[:3,3]=p
       opts.append((float(np.linalg.norm(S@R.T+p-desired,axis=1).mean()),M,dst.rotations(q)[0,4:].cpu().numpy()))
 error,M,fr=min(opts,key=lambda x:x[0]);return M,fr,(tar-anchor)@reflect.T+targ_center,reflect@np.array(conf['thumb_outward']),error
def mirror(k):
 donor=k.replace('right_arm','left_arm') if k.endswith('right_arm') else k.replace('left_arm','right_arm')
 base,c,T,pts=geometry(k);b,e=c['begin'],c['end'];s=c['side'];h=Rig(RUN);orig=dict(np.load(base/'worker.npz'));init=dict(np.load(ROOT/'pinch/final'/k/'worker.npz'));dst=ROOT/'mirror_final/final'/k;dst.mkdir(parents=True,exist_ok=True);best=1e6
 for variant in ['canonical_final','second_final']:
    HH,fr,tar,normal,mirror_error=templates(k,donor,variant);center=shaft(pts,tar[:,1].mean())[0]
    for ang in [0,22,-22,44,-44,66,-66,90,-90]:
        r=Rotation.from_euler('y',ang,degrees=True).as_matrix();M=HH.copy();M[:3,:3]=r@HH[:3,:3];M[:3,3]=r@(HH[:3,3]-center)+center;targ=(tar-center)@r.T+center
        d,fit=carry(h,orig,init,T,M,fr,s,b,e,center,k);sc=score(h,d,k,s,b,e,T,pts,r@normal,targ)
        if sc<best:
            best=sc;cfg=read(ROOT/'pinch/final'/k/'pinch.json');np.savez_compressed(dst/'worker.npz',**d);cfg.update(solver='mirror.py',donor=donor,donor_version=variant,mirror_error_mm=mirror_error*1000,roll_degrees=ang,canonical_hand_to_object=M.tolist(),native_finger_rotations=fr.tolist(),surface_targets_m=targ.tolist(),thumb_outward=(r@normal).tolist(),output_sha256=sha(dst/'worker.npz'));write(dst/'pinch.json',cfg)
        print(k,variant,ang,sc,flush=True)
if __name__=='__main__':mirror(sys.argv[1])

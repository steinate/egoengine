"""Retarget the left arm around the tracked pinch point in the original camera."""
from fold_data import *
from scipy.spatial.transform import Rotation
from shoulder import humeral
import shutil,hashlib
def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def solve(k):
    m,h,original,globals_,z,events,patches=setup(k);M=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy'];I=np.arange(len(M));js=[h.idx('L_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];rest=h.rest[js,:3,:3];parent=globals_[:,h.parents[js[0]]];local=original['local'];link=local[:,js][:,:,:3,3];wrist=globals_[:,js[-1]];N=len(I);bone=h.rest[js[2],:3,3].copy();bone/=np.linalg.norm(bone)
    # Pose a relaxed, in-view hand near the beginning and end of the original reach.
    sample=np.rint(46+np.logaddexp(0,(I-46)/5.)*5).astype(int)
    sample=np.rint(1041-np.logaddexp(0,(1041-sample)/5.)*5).astype(int)
    lo=np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41])*D;hi=np.array([38,24,155,155,155,143,81,45,21,41])*D
    rr=rest.transpose(0,2,1)@local[:,js,:3,:3]
    q0=np.c_[euler(rr[:,0],'XZY')[:,:2],logrot(rr[:,1]),euler(rr[:,2],'XYZ')[:,:2],euler(rr[:,3],'YXZ')]
    def rotation(q):
        return np.stack([axis(0,q[:,0])@axis(2,q[:,1]),exp(q[:,2:5]),axis(0,q[:,5])@axis(1,q[:,6]),axis(1,q[:,7])@axis(0,q[:,8])@axis(2,q[:,9])],1)
    pivot=patches[:,1];w0=wrist[sample];delta=w0[:,:3,3]-pivot;unit=delta/np.linalg.norm(delta,axis=1,keepdims=True)
    eye=np.eye(10);xproj=project(pivot,M,K)
    variants=[('A',-.45,.72,-.85,0),('B',-.9,.55,-.75,-20),('C',-.35,1.,-.9,24),('D',-.9,.65,-.95,25),('E',-.45,.9,-.4,-30)]
    if sys.argv[2:3]==['sweep']:
        variants=[('F',-.45,.68,-1.6,40),('G',-.65,.65,-1.3,65),('H',-.25,.80,-1.5,-45),('J',-.25,.80,-1.7,88),('K',-.6,.67,-1.6,-70)]
    if sys.argv[2:3]==['fold']:
        variants=[('L',-.35,1.,-.9,24),('M',-.45,.94,-.7,-10),('N',-.37,.98,-.88,15),('P',-.35,1.,-.88,25)]
    if sys.argv[2:3]==['finish']:
        variants=[('Q',-.35,1.,-.9,24),('S',-.45,.94,-.7,-10)]
    if sys.argv[2:3]==['digits']:
        variants=[('T1',-.55,1.3,-.3,-80),('T2',-.45,1.1,-.65,88),('T3',.25,1.05,-.48,45),('T4',.65,1.25,-.50,-70),('T5',-1.2,1.05,-.45,-90),('T6',-.15,1.3,-.25,10),('T7',.65,1.05,-.9,85),('T8',-1.05,1,-.3,112)]
    if sys.argv[2:3]==['refined']:
        variants=[('TU',-.45,1.1,-.65,88),('TV',-.85,1.15,-.48,-82),('TW',-.78,1.19,-.43,-80)]
    if sys.argv[2:3]==['five']:
        variants=[('T5',-1.2,1.05,-.45,-90)]
    phase_trials={'TE1':(-1.2,.65,-1,-46),'TE2':(-1.15,.63,-.53,-70),'TE3':(-1.35,.28,-.92,-80),'TE4':(-1.2,.35,-.45,-70)}
    safe_trials={'TZ1':.6,'TZ2':.8,'TZ3':.48}
    if sys.argv[2:3]==['safe']:
        phase_trials={key:(-1.2,.65,-1,-46) for key in safe_trials}
    if sys.argv[2:3] in (['early'],['safe']):
        variants=[(key,-1.2,1.05,-.45,-90) for key in phase_trials]
        pivot=patches[:,1].copy();pivot[I<418]=patches[I<418,0]
        delta=w0[:,:3,3]-pivot;unit=delta/np.linalg.norm(delta,axis=1,keepdims=True)
    for label,lateral,down,front,twist in variants:
        # Ease in before the top edge of the image; maintain the grasp through the fold.
        mix=smooth((I-716)/82)*smooth((1068-I)/66)
        direction=np.tile([lateral,down,front],(N,1));roll=np.full(N,twist,dtype=float)
        if label in 'LMNPQS' or label.startswith('T'):
            begin,full,back,stop={'L':(778,806,967,1004),'M':(782,810,960,1001),'N':(784,809,972,1005),'P':(792,815,965,1000),'Q':(778,806,965,1004),'S':(782,810,960,1001)}.get(label,(798,821,959,983))
            if label=='TU':begin,full,back,stop=788,830,949,992
            if k.endswith('pants') and not label.startswith('T'):begin,full=731,770
            w=smooth((I-begin)/(full-begin))*smooth((stop-I)/(stop-back))
            near=np.array([-.9,.55,-.75])
            direction=near+(direction-near)*w[:,None];roll=-20+(roll+20)*w
            if label not in 'QS' and not label.startswith('T'):mix=smooth((I-716)/82)*smooth((1030-I)/40)
        if label in phase_trials:
            fades=smooth((I-185)/55)*smooth((415-I)/35)+smooth((I-453)/50)*smooth((809-I)/48)
            combined=np.maximum(mix,fades);u=fades/np.maximum(combined,1e-10)
            param=phase_trials[label];direction+=(np.array(param[:3])-direction)*u[:,None];roll+=(param[3]-roll)*u;mix=combined
        aim=(M[:,:3,:3].transpose(0,2,1)@direction[:,:,None])[:,:,0];aim/=np.linalg.norm(aim,axis=1,keepdims=True);cross=np.cross(unit,aim);ang=np.arctan2(np.linalg.norm(cross,axis=1),(unit*aim).sum(1));cross/=np.maximum(np.linalg.norm(cross,axis=1,keepdims=True),1e-12)
        swing=exp(cross*(ang*mix)[:,None]);Q=exp(aim*(roll*D*mix)[:,None])@swing
        if label in safe_trials:
            from contact import skin_points
            from scipy.ndimage import minimum_filter1d
            # Back off the wrist rotation where it would put the native skin through the desk.
            fit=json.loads((Path(m['layout'])/'fit.json').read_text());table=np.asarray(fit['table_corners']);floor=table[0,2]
            idx=np.flatnonzero((fades>0)&(I<809));vec=logrot(Q);limit=np.full(N,1.);rotations=np.linspace(0,safe_trials[label],17)
            for frames in np.array_split(idx,35):
                pts=skin_points(run,'L',globals_[sample[frames]],slice(None));cen=pivot[frames,None];orig=pts-cen
                shoulder=globals_[frames,js[1],:3,3];origlen=np.linalg.norm(w0[frames,:3,3]-shoulder,axis=1)
                cap=np.zeros(len(frames));safe=np.ones(len(frames),bool)
                for alpha in rotations:
                    rot=exp(vec[frames]*alpha);points=orig@rot.transpose(0,2,1)+cen
                    inside=(points[:,:,:2]>=table[:,:2].min(0)).all(2)&(points[:,:,:2]<=table[:,:2].max(0)).all(2)
                    clearance=np.where(inside,points[:,:,2]-floor,1.).min(1)
                    wr=cen[:,0]+(rot@delta[frames,:,None])[:,:,0];dist=np.linalg.norm(wr-shoulder,axis=1)
                    safe &= (clearance>=-.0006)&(dist<=origlen+.018)
                    cap[safe]=alpha
                limit[frames]=cap
            limit=np.minimum(limit,gaussian_filter1d(minimum_filter1d(limit,7),2.5))
            # Ease back into the final fold, whose left wrist already clears the desk.
            u=smooth((I-735)/62)
            limit=np.where(I>=735,limit+(1-limit)*u,limit)
            Q=exp(vec*limit[:,None])
        target=w0.copy();target[:,:3,:3]=Q@w0[:,:3,:3];target[:,:3,3]=pivot+(Q@delta[:,:,None])[:,:,0]
        if (label in 'LMNPQS' or label.startswith('T')) and k.endswith('pants'):
            target[:,2,3]+=.009*smooth((I-72)/8)*smooth((91-I)/5)
        # Pin the same material landmark even when the exact requested wrist angle is unreachable.
        held=(I>=750)&(I<1020)
        if label in phase_trials:held |= ((I>=150)&(I<400))|((I>=455)&(I<750))
        off=w0[:,:3,:3].transpose(0,2,1)@(-delta[:,:,None]);off*=held[:,None,None];point=target[:,:3,3]+(target[:,:3,:3]@off)[:,:,0]
        def residual(q):
            mats=rotation(q);r=parent[:,:3,:3];p=parent[:,:3,3]
            for a in range(4):p=p+(r@link[:,a,:,None])[:,:,0];r=r@rest[a]@mats[:,a]
            sh=Rotation.from_matrix(mats[:,1]).as_quat();tw=np.abs((2*np.arctan2(sh[:,:3]@bone,sh[:,3])+np.pi)%(2*np.pi)-np.pi)
            return np.c_[(p+(r@off)[:,:,0]-point)*2.7,(r-target[:,:3,:3]).reshape(N,9)*.045,np.maximum(tw-89.1*D,0)*.8,np.maximum(np.linalg.norm(q[:,2:5],axis=1)-154.5*D,0)*.8,np.maximum(np.linalg.norm(q[:,:2],axis=1)-42.7*D,0)*.8]
        q=q0[sample].clip(lo,hi)
        for it in range(105):
            prior=gaussian_filter1d(q,3 if it<70 else 1.8,axis=0,mode='nearest');reg=.04 if it<70 else .032;f=residual(q);j=np.stack([(residual(q+t*.00004)-f)/.00004 for t in eye],2);jt=j.transpose(0,2,1);grad=(jt@f[:,:,None])[:,:,0]+reg**2*(q-prior);H=jt@j+eye*(.000008+reg**2);block=((q<lo+.00009)&(grad>0))|((q>hi-.00009)&(grad<0));H*=~(block[:,:,None]|block[:,None,:]);H+=eye*block[:,None,:];dq=np.linalg.solve(H,(-grad*~block)[:,:,None])[:,:,0];q=(q+.85*dq/np.maximum(1,np.abs(dq).max(1)/.15)[:,None]).clip(lo,hi)
        d=original.copy();l=d['local']=local.copy();l[:,js,:3,:3]=rest@rotation(q)
        for j,name in enumerate(h.names):
            if name.startswith('L_') and any(a in name for a in ['Index','Mid','Ring','Pinky','Thumb']):l[:,j,:3,:3]=local[sample,j,:3,:3]
        # Keep the unmodified primary fold bit-for-bit after arrival at the fabric.
        if label in phase_trials:l[91:160]=local[91:160]
        else:l[91:716]=local[91:716]
        if label not in 'LMNPQS' and not label.startswith('T'):l[78:716]=local[78:716]
        sc,_=measure(h,l,z['timestamp_s']);ax=evaluate(h,l);bad={i for i,row in enumerate(sc) if (row>h.cap[i]+.025).any()}|{h.idx(name) for name,row in ax.items() if row['max_excess_deg']>.08};restore(h,l,'L',bad)
        if label in 'QS' or label.startswith('T'):
            # Limit isolated wrist-speed spikes without smoothing the pinch trajectory elsewhere.
            for correction in range(3):
                R=h.fk(l,d['world_transform'])[:,js[-1],:3,:3];angles=np.linalg.norm(logrot(R[1:]@R[:-1].transpose(0,2,1)),axis=1)/D;bad=np.flatnonzero(angles>6.91)
                if not len(bad):break
                wgt=np.exp(-.5*((I[:,None]-bad[None,:]-.5)/2.4)**2).max(1)
                for j in js:
                    x=logrot(h.rest[j,:3,:3].T@l[:,j,:3,:3]);l[:,j,:3,:3]=h.rest[j,:3,:3]@exp(x+.7*wgt[:,None]*(gaussian_filter1d(x,1.35,axis=0,mode='nearest')-x))
        p=folder/label/'tasks'/k;p.mkdir(parents=True,exist_ok=True);worker=p/'worker.npz';np.savez_compressed(worker,**d);info={**m,'worker':str(worker),'worker_sha256':hashlib.sha256(worker.read_bytes()).hexdigest(),'ego_mesh':'left_forearm'};(p/'input.json').write_text(json.dumps(info));shutil.copy2(folder/'tasks'/k/'extrinsics.npz',p/'extrinsics.npz')
        sc,_=measure(h,l,z['timestamp_s']);ax=evaluate(h,l);print(k,label,'excess',np.max(sc-h.cap),'humerus',abs(humeral(h,l,'L')).max(),'axes_ok',all(row['max_excess_deg']<=.1 for row in ax.values()),flush=True)
if __name__=='__main__':solve(sys.argv[1])

"""Track a material grasp with smooth bounded native joints and a clear approach corridor."""
from feature import inputs,model,rings
from side_reach import *
from polish import restore
from joints import measure
from joint_axes import evaluate
from scipy.ndimage import gaussian_filter1d as blur
def run_one(k,variant,dest,clearance=.065):
    name,s,(m,d,h,g,e,b,end,tri,T,c,u)=inputs(k);F=model(k,tri,T,b);base=out/('pour-'+variant)/'final'/k
    ident=int(np.load(base/'grip.npz')['proto']);proto=np.load(out/'library'/k/(str(ident)+'.npz'));initial=np.load(out/('reachproto:'+str(ident))/'final'/k/'reach.npz')
    I=np.arange(len(T));N=len(I);l=d['local'];js=[h.idx(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];R=h.rest[js,:3,:3];par=g[:,h.parents[js[0]]];trans=l[:,js][:,:,:3,3];ww=g[:,js[-1]];O=T@np.linalg.inv(T[b]);W=proto['wrist'];target=O@W;bone=trans[0,2].copy();bone/=np.linalg.norm(bone)
    outward=W[:3,3]-F['center'];outward[2]=np.clip(outward[2],-.012,.035)
    if name=='pot':
        xyz=tri@T[b,:3,:3].T+T[b,:3,3];unit=F['center'][:2]-rings(xyz,F['center'][2])[0][0];unit/=np.linalg.norm(unit);outward[:2]+=unit*.035
    outward/=np.linalg.norm(outward);enter=smooth((I-max(0,b-65))/max(1,min(38,b-22)));exit=smooth((end+44-I)/32);engage=smooth((I-b+28)/24)*smooth((end+24-I)/24);mix=enter*exit
    # At release both recorded pots drop under gravity. The hand withdraws from the last
    # supported material frame instead of chasing the fall and twisting the wrist.
    free=dest.startswith('drop') and name=='pot'
    if free:
        speed=np.r_[0,np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1)]
        onset=next((i for i in range(end-8,min(end+2,N)) if speed[i]>.007),end)
        pivot=onset-1
        lead=9 if 'early' in dest else 5 if 'fast' in dest else 2
        release=smooth((I-pivot+lead)/(14 if lead>2 else 16))
        target[pivot:]=target[pivot];target[:,:3,3]+=release[:,None]*np.array([0.,0.,.040])
        engage=smooth((I-b+28)/24)*(1-release)
    offset=(1-engage)*clearance;target[:,:3,3]+=O[:,:3,:3]@outward*offset[:,None];goal=ww.copy();goal[:,:3,3]+=(target[:,:3,3]-ww[:,:3,3])*mix[:,None];goal[:,:3,:3]=ww[:,:3,:3]@exp(logrot(ww[:,:3,:3].transpose(0,2,1)@target[:,:3,:3])*mix[:,None])
    for j,n in enumerate(h.names):
        if n.startswith(s+'_') and any(a in n for a in ['Thumb','Index','Mid','Ring','Pinky']):
            rr=l[:,j,:3,:3].copy();f=proto['fingers'][j];l[:,j,:3,:3]=rr@exp(logrot(rr.transpose(0,2,1)@f)*(mix*(.24+.76*engage))[:,None])
    RR=R.transpose(0,2,1)@l[:,js,:3,:3];q0=np.c_[euler(RR[:,0],'XZY')[:,:2],logrot(RR[:,1]),euler(RR[:,2],'XYZ')[:,:2],euler(RR[:,3],'YXZ')]
    lo=np.array([-10,-24,-155,-155,-155,3,-81,-45,-21,-41])*D;hi=np.array([38,24,155,155,155,143,81,45,21,41])*D
    def matrices(q):
        return np.stack((axis(0,q[:,0])@axis(2,q[:,1]),exp(q[:,2:5]),axis(0,q[:,5])@axis(1,q[:,6]),axis(1,q[:,7])@axis(0,q[:,8])@axis(2,q[:,9])),1)
    def residual(q):
        rs=matrices(q);rot=par[:,:3,:3];x=par[:,:3,3]
        for a in range(4):
            x=x+(rot@trans[:,a,:,None])[:,:,0];rot=rot@R[a]@rs[:,a]
        sh=Rotation.from_matrix(rs[:,1]).as_quat();tw=np.abs((2*np.arctan2(sh[:,:3]@bone,sh[:,3])+np.pi)%(2*np.pi)-np.pi)
        return np.c_[x-goal[:,:3,3],.065*(rot-goal[:,:3,:3]).reshape(N,9),np.maximum(tw-89.1*D,0)*.6,np.maximum(np.linalg.norm(q[:,2:5],axis=1)-154.5*D,0)*.6,np.maximum(np.linalg.norm(q[:,:2],axis=1)-42.8*D,0)*.6]
    q=np.column_stack([np.interp(I,initial['i'],initial['q'][:,n]) for n in range(10)]);q=np.clip(blur(q,5,axis=0),lo,hi)
    if free:q[pivot:]=q[pivot]+(q0[pivot:]-q[pivot])*smooth((I[pivot:]-pivot-9)/28)[:,None]
    eye=np.eye(10)
    for it in range(160):
        # Smooth branch choices in the redundant arm, tighten to the material pose.
        sigma=4 if it<65 else 2.4 if it<110 else 1.4
        qnear=blur(q,sigma,axis=0,mode='nearest');reg=.044 if it<90 else .036
        f=residual(q);J=np.stack([(residual(q+row*.000045)-f)/.000045 for row in eye],2);jt=J.transpose(0,2,1);grad=(jt@f[:,:,None])[:,:,0]+reg**2*(q-qnear);H=jt@J+eye*(.000003+reg**2);block=((q<=lo+.00005)&(grad>0))|((q>=hi-.00005)&(grad<0));H*=~(block[:,:,None]|block[:,None,:]);H+=eye*block[:,None,:];dq=np.linalg.solve(H,(-grad*(~block))[:,:,None])[:,:,0];dq/=np.maximum(1,abs(dq).max(1)/.18)[:,None]
        q=np.clip(q+dq*.83,lo,hi)
    for a,j in enumerate(js):l[:,j,:3,:3]=R[a]@matrices(q)[:,a]
    t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(sc) if (z>h.cap[i]+.03).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,bad)
    destdir=out/('pour-'+dest)/'final'/k;destdir.mkdir(parents=True,exist_ok=True);np.savez_compressed(destdir/'worker.npz',**d);write(destdir/'source.json',read(base/'source.json'));np.savez(destdir/'grip.npz',**dict(np.load(base/'grip.npz')))
    print(k,dest,'wrist residual mm',np.quantile(np.linalg.norm(residual(q)[b:end,:3],axis=1),[.5,.95,1])*1000,'polished',[h.names[i] for i in bad],flush=True)
if __name__=='__main__':
    with threadpool_limits(1):run_one(*sys.argv[2:5])

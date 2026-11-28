"""Swivel an active elbow around the shoulder–wrist line without moving the grip."""
from bounded_refit import *
from grasp_check import inspect_grasp
from qualify_digit_fit import certify
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
def solve(k,num):
    src=root/'final'/k;dst=root/'candidates'/str(num)/k
    warm=90 if num in (95,96,98) else 92 if num==97 else None
    if warm:src=root/'candidates'/str(warm)/k
    d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);ix,_=arm(h,l,g,'L')
    cam=np.load(root/'review/eyes'/k/'extrinsics.npz')['T_world_from_camera_usd'][:,:3,3]
    n=len(g);shoulder,elbow,wrist=g[:,ix[1],:3,3],g[:,ix[2],:3,3],g[:,ix[3],:3,3]
    axis=wrist-shoulder;axis/=np.linalg.norm(axis,axis=1)[:,None]
    par,upper,fore,hand=[g[:,j,:3,:3] for j in ix]
    def rotations(phi):
        rr=Rotation.from_rotvec(axis*phi[:,None]).as_matrix()
        return par.transpose(0,2,1)@rr@upper,fore.transpose(0,2,1)@rr.transpose(0,2,1)@hand,((rr@(elbow-shoulder)[:,:,None])[:,:,0]+shoulder)
    def gap(a,b):
        u=b-a;t=np.clip(((cam-a)*u).sum(1)/(u*u).sum(1),0,1);return np.linalg.norm(cam-a-u*t[:,None],axis=-1)
    sh=shape();bone=g[:,h.idx('Spine02')];toch=bone[:,:3,:3]@sh[2].T
    ang=np.deg2rad(np.arange(-105,106,1) if num>=88 else np.arange(-110,111,2));cost=[];prior=l.copy()
    for x in ang:
        l[:,ix[1],:3,:3],l[:,ix[3],:3,:3],e=rotations(np.full(n,x))
        q=params(h,l,ix);delta=np.maximum(q-hi,0)+np.maximum(lo-q,0)
        excess=np.maximum(Rotation.from_matrix((h.rest[ix[1],:3,:3].T@l[:,ix[1],:3,:3])).magnitude()-np.deg2rad(h.cap[ix[1],0]),0)
        rr=Rotation.from_rotvec(q[:,2:5]).as_quat();ax=h.rest[ix[2],:3,3];ax=ax/np.linalg.norm(ax)
        tw=np.maximum(np.abs(2*np.arctan2(rr[:,:3]@ax,rr[:,3]))-1.567,0)
        dstcam=np.minimum(gap(shoulder,e),gap(e,wrist))
        torso=np.zeros(n)
        if warm:
            for frac in np.linspace(0,1,9):
                probe=e*(1-frac)+wrist*frac
                v=((probe-bone[:,:3,3])[:,None]@toch)[:,0]
                torso=np.maximum(torso,np.maximum((.060 if frac<.8 else .040)-clearance(v,sh),0))
        cost.append((np.maximum(.103-dstcam,0)*500)**2+(delta**2).sum(1)*8000+(excess**2+tw**2)*8000+.5*x*x+(torso*900)**2)
    cost=np.stack(cost,1);prev=cost[0];history=[];transition=(ang[:,None]-ang[None,:])**2*1500
    if num>=88:
        transition[np.abs(ang[:,None]-ang[None,:])>np.deg2rad(1.01)]=1e10
    for i in range(1,n):
        v=prev[:,None]+transition;j=v.argmin(0);history.append(j);prev=v[j,np.arange(len(j))]+cost[i]
    col=prev.argmin();vals=[col]
    for j in reversed(history):col=j[col];vals.append(col)
    phi=gaussian_filter1d(ang[vals[::-1]],(7 if num>=95 else 3));
    if num==96:phi*=.78
    if num==99:phi*=.6
    if num==100:phi*=.38
    l[:]=prior;l[:,ix[1],:3,:3],l[:,ix[3],:3,:3],e=rotations(phi)
    if num>=87:
        q=project(params(h,l,ix),h,ix);l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    write(dst/'solver.json',dict(read(src/'solver.json'),elbow_swivel_deg=list(np.rad2deg(phi).round(4)),capsule_gap_min_mm=float(np.minimum(gap(shoulder,e),gap(e,wrist)).min()*1000)))
    inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);inspect_grasp(k,dst);certify(k,num,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]))

"""Register the distinct dual-handle drawer from two calibrated RGB views and track its travel."""
from asset_identity import *
from mechanism import matrix,tp,Usd,UsdGeom,mo
from scipy.optimize import least_squares,minimize_scalar
from scipy.spatial.transform import Rotation
from scipy.ndimage import median_filter
from hashlib import sha256
KEY='push_the_storagefurniture_left_arm_bottom'
# Measurements in resized original camera frames. Clipped or occluded features are omitted.
OBS=[(0,'head',29,111,103),(0,'head',28,174,109),(0,'head',19,124,38),(0,'head',18,182,41),
     (0,'hand_left',29,280,215),(0,'hand_left',19,284,116),(0,'hand_left',9,291,54),
     (74,'hand_left',29,143,171),(74,'hand_left',28,339,151),(74,'head',28,174,109),
     (148,'head',28,182,92),(148,'head',18,182,41),(148,'hand_left',29,110,192)]
def main():
    k=KEY;d=D/k;t=np.load(d/'trajectory.npz');out=HERE/'registered_scene'/k;out.mkdir(exist_ok=True,parents=True)
    cache=D/'meshes/storagefurniture_bottom/StorageFurniture11-push.npz';m=loadcache(cache);st=Usd.Stage.Open(m['asset'])
    points={}
    for p in st.Traverse():
        if p.IsA(UsdGeom.Mesh) and '/visuals/handle_' in str(p.GetPath()):
            V=tp(matrix(p),np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()))
            points[int(p.GetName().split('_')[-1])]=(V.min(0)+V.max(0))*.5*m['scale']
    n=len(t['frame_index']);roots=root_series(t,k)
    K={cam:view(d,t,cam,0)[1] for cam in ['head','hand_left']}
    ex={cam:np.linalg.inv(t['camera2env_'+cam])@roots for cam in K}
    def proj(par,f,cam,h,q):
        p=points[h]*par[4]
        if h in (28,29):p=p+q*m['axis']
        xyz=tp(ex[cam][f],Rotation.from_rotvec([0,0,par[3]]).apply(p)+par[:3])
        M=K[cam];return M[:2,2]+M[[0,1],[0,1]]*xyz[:2]/xyz[2]*[-1,1]
    def residual(par,obs):
        return np.array([proj(par,f,cam,h,par[5+[0,74,148].index(f)])-[u,v] for f,cam,h,u,v in obs])
    par=np.array([0,0,0,0,1,.09,.09,0]);lower=[-.04]*3+[-.10,.85,-.012,-.012,-.012];upper=[.04]*3+[.10,1.18,.19,.19,.19]
    def fit(ob):
        return least_squares(lambda p:np.r_[residual(p,ob).ravel(),p[:3]*45,p[3]*8,(p[4]-1)*12],par,bounds=(lower,upper),loss='soft_l1').x
    best=fit(OBS);hold=[]
    for j,ob in enumerate(OBS):
        sol=fit([p for i,p in enumerate(OBS) if i!=j]);hold.append(round(float(np.linalg.norm(residual(sol,[ob]))),2))
    # Track the exposed right tip of the right grip in head RGB, at original resolution.
    src=Path(json.loads((d/'source.json').read_text())['video']);cap=cv2.VideoCapture(str(src));ims=[]
    while True:
        ok,img=cap.read()
        if not ok:break
        ims.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
    cap.release();assert len(ims)==n;scale=ims[0].shape[1]/360
    # Stationary structural edges are excluded; features come only from the moving drawer front.
    mask=np.zeros_like(ims[0])
    for x,y in [(174,109),(110,103),(199,126),(193,86)]:
        cv2.rectangle(mask,tuple(np.rint(np.array([x-7,y-3])*scale).astype(int)),tuple(np.rint(np.array([x+7,y+3])*scale).astype(int)),255,-1)
    points0=cv2.goodFeaturesToTrack(ims[0],100,.009,3,mask=mask)
    ids=np.arange(len(points0));fpts=points0.copy();track=[];vis=[]
    for i in range(n):
        if i:
            cur,ok,_=cv2.calcOpticalFlowPyrLK(ims[i-1],ims[i],fpts,None,winSize=(21,21),maxLevel=3)
            back,stat,_=cv2.calcOpticalFlowPyrLK(ims[i],ims[i-1],cur,None,winSize=(21,21),maxLevel=3)
            keep=(ok[:,0]>0)&(stat[:,0]>0)&(np.linalg.norm((back-fpts)[:,0],axis=1)<1.2);ids=ids[keep];fpts=cur[keep]
        initial=points0[ids,0]/scale;now=fpts[:,0]/scale
        # Use consensus displacement of projected CAD handles; reject grip features covered by the robot.
        def err(q):
            disp=now-initial
            right=proj(best,i,'head',28,q)-proj(best,0,'head',28,best[5])
            left=proj(best,i,'head',29,q)-proj(best,0,'head',29,best[5]);choose=initial[:,0]>145
            er=np.linalg.norm(disp-np.where(choose[:,None],right,left),axis=1);return np.mean(np.sort(er)[:max(4,int(.46*len(er)))])
        res=minimize_scalar(err,bounds=(-.012,.18),method='bounded');track.append(res.x);vis.append([len(ids),round(float(res.fun),3)])
    q=median_filter(track,3,mode='nearest');old=np.load(d/'q-tracked.npy');files=[src,Path(m['asset']),d/'trajectory.npz',cache]
    rec=dict(key=k,asset=m['asset'],cache=str(cache),source_sha256={str(f):sha256(f.read_bytes()).hexdigest() for f in files},handle_observations=OBS,leave_one_out_px=hold,landmark_residual_px=np.linalg.norm(residual(best,OBS),axis=1).round(2).tolist(),registration=best[:5].tolist(),independent_q_m=best[5:].tolist(),optical_q_m=q[[0,74,148]].tolist(),old_q_m=old[[0,74,148]].tolist(),median_tracking_residual_px=float(np.median(np.asarray(vis)[:,1])),source='registered published base and original head/wrist calibration; stage candidate for verification only')
    np.savez_compressed(out/'registration.npz',q=q,old_q=old,landmark_parameters=best,point_tracks_quality=vis);(out/'registration.json').write_text(json.dumps(rec,indent=2));print(rec['registration'],rec['independent_q_m'],rec['optical_q_m'],hold)
if __name__=='__main__':main()

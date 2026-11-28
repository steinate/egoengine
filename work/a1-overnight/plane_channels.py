"""Check camera slot ordering using recorded RGB camera motion and triangulation, across episodes."""
from source_plane import *
from itertools import permutations
def audit(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw']);conf=json.loads((raw/'lmdb/info.json').read_text());names=[q.replace('_camera_params','') for q in conf if q.endswith('_camera_params')];w=json.loads((here/'table_witness'/(k+'.json')).read_text())
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        series=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(names),4,4);cfg=pickle.loads(tx.get(b'json_data'))
    frames=[0,len(series)//8,len(series)//4,len(series)//2,3*len(series)//4];fd={};out=here/'rgb_support';low=w['witness_height']
    for s in names:
        cap=cv2.VideoCapture(str(raw/('images.rgb.'+s)/'demo.mp4'));sift=cv2.SIFT_create(nfeatures=3800,contrastThreshold=.016)
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read()
            if not ok:continue
            h,wd=img.shape[:2];K=np.array(cfg[s+'_camera_params']);native=(1280,720) if s=='head' else (640,480)
            K[0]*=wd/native[0];K[1]*=h/native[1];kp,d=sift.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),None);fd[s,f]=np.array([pt.pt for pt in kp]),d,K
            if f==0:cv2.imwrite(str(out/(k+'-'+s+'.jpg')),cv2.resize(img,(400,230)))
        cap.release()
    data={};bf=cv2.BFMatcher()
    for a,(pa,da,ka) in fd.items():
        for b,(pb,db,kb) in fd.items():
            if a>=b or da is None or db is None:continue
            if a[0]==b[0] and abs(frames.index(a[1])-frames.index(b[1]))!=1:continue
            if a[0]!=b[0] and a[1]!=b[1]:continue
            m=bf.knnMatch(da,db,k=2);ids=[(q.queryIdx,q.trainIdx) for q,v in m if q.distance<v.distance*.70]
            if len(ids)<10:continue
            i,j=np.array(ids).T;data[a,b]=pa[i],pb[j]
    scores=[]
    for order in permutations(range(3)):
        total=0;table=0;pos=[]
        for (a,b),(uv,vv) in data.items():
            C=series[a[1],order[names.index(a[0])]]@np.diag([1,-1,-1,1]);D=series[b[1],order[names.index(b[0])]]@np.diag([1,-1,-1,1]);base=np.linalg.norm(C[:3,3]-D[:3,3]);P=fd[a][2]@np.linalg.inv(C)[:3];Q=fd[b][2]@np.linalg.inv(D)[:3]
            if base<.05:continue
            p=cv2.triangulatePoints(P,Q,uv.T,vv.T).T;p/=p[:,3:];xx=p@P.T;yy=p@Q.T;err=np.maximum(np.linalg.norm(xx[:,:2]/xx[:,2:]-uv,axis=1),np.linalg.norm(yy[:,:2]/yy[:,2:]-vv,axis=1))
            ok=(err<.8)&(xx[:,2]>.1)&(yy[:,2]>.1)&(xx[:,2]<2.);total+=int(ok.sum());n=int((ok&(abs(p[:,2]-low)<.04)).sum());table+=n;pos.extend(p[ok,:3].tolist())
        pp=np.array(pos).reshape(-1,3);z=pp[:,2];scores.append(dict(order=order,total=total,table=table,z_quantiles=np.round(np.percentile(z,[10,25,50,75,90]),3).tolist() if total else []))
    shapes={str(k):[list(np.array(row).shape) for row in (v[0],v[2])] for k,v in fd.items()};primary=dict(key=k,names=names,camera_motion=[np.round(np.ptp(series[:,j,:3,3],axis=0),3).tolist() for j in range(3)],scores=scores,images=shapes)
    (out/(k+'-channel.json')).write_text(json.dumps(primary));print(k,names,primary['camera_motion'],sorted(scores,key=lambda j:-j['table'])[:3],flush=True)
if __name__=='__main__':
    for k in ['insert_the_markpen_in_penholder_left_arm','insert_the_flower_in_vase_left_arm','hang_the_cup_on_rack_left_arm']:audit(k)

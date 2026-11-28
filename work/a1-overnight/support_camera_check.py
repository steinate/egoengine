"""Verify source multiview geometry against recorded rigid landmarks before inferring a support plane."""
from source_plane import *
def inspect(k):
    meta=json.loads((here.parent/'a1-camera-release/published'/k/'tasks/input.json').read_text());r=Path(meta['raw']);conf=json.loads((r/'lmdb/info.json').read_text());names=[n.removesuffix('_camera_params') for n in conf if n.endswith('_camera_params')]
    with lmdb.open(str(r/'lmdb'),readonly=True,lock=False,readahead=False) as db,db.begin() as tx:
        series=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(names),4,4)
    z=np.load(here/'native_hulls'/k/'world.npz');namesobj=json.loads((here/'table_witness'/(k+'.json')).read_text());objs=[namesobj['fixture'],namesobj['object']];colors=[(80,25,245),(30,225,25)];samples=[]
    for clip,frac in enumerate([0,.15,.55]):
        f=int(frac*(len(series)-1));row=[]
        for j,s in enumerate(names):
            cap=cv2.VideoCapture(str(r/('images.rgb.'+s)/'demo.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();cap.release();H,W=img.shape[:2];K=np.array(conf[s+'_camera_params'],dtype=float);cam=series[f,j]@np.diag([1.,-1.,-1.,1.])
            # Use the recorded K in its sensor resolution; verify against both silhouettes.
            nominal=(1280,720) if s=='head' else (640,480);K[0]*=W/nominal[0];K[1]*=H/nominal[1]
            for ob,col in zip(objs,colors):
                T=np.load(here.parent/'a1-hoi-quality'/k/'objects'/ob/'field.npz')['T'];M=T[f]@np.linalg.inv(T[0]);V=np.concatenate([v for key,v in z.items() if key.startswith(ob+'_')]);V=V@M[:3,:3].T+M[:3,3];C=(V-cam[:3,3])@cam[:3,:3];C=C[C[:,2]>.025];uv=C@K.T;u=np.round(uv[:,:2]/uv[:,2:]).astype(np.int32)
                if len(u)>2:cv2.polylines(img,[cv2.convexHull(u)],True,col,2)
            cv2.putText(img,s+' '+str(f),(3,25),cv2.FONT_HERSHEY_SIMPLEX,.75,(34,40,220),2);row.append(cv2.resize(img,(400,230)))
        samples.append(np.hstack(row))
    cv2.imwrite(str(here/'rgb_support'/(k+'-landmarks.jpg')),np.vstack(samples))
if __name__=='__main__':
    for k in ['insert_the_flower_in_vase_right_arm','insert_the_flower_in_vase_left_arm','hang_the_cup_on_rack_right_arm','insert_the_markpen_in_penholder_left_arm']:inspect(k)

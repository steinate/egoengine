"""Reconstruct one static tabletop border from multiple moving wrist and head cameras."""
from source_plane import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from itertools import combinations

def collect(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw']);conf=json.loads((raw/'lmdb/info.json').read_text());names=[p.removesuffix('_camera_params') for p in conf if p.endswith('_camera_params')]
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False) as db,db.begin() as tx:
        poses=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,3,4,4)
    caps=[cv2.VideoCapture(str(raw/('images.rgb.'+s)/'demo.mp4')) for s in names];frames=np.unique(np.linspace(0,len(poses)-1,14,dtype=int));bank={};mosaic=[]
    for i,f in enumerate(frames):
        row=[]
        for j,s in enumerate(names):
            cap=caps[j];cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,img=cap.read();assert ok;K=np.array(conf[s+'_camera_params']);nom=(1280,720) if s=='head' else (640,480);K[0]*=400/nom[0];K[1]*=230/nom[1];C=poses[f,j]@np.diag([1.,-1.,-1.,1.]);P=K@np.linalg.inv(C)[:3];im=cv2.resize(img,(400,230))
            lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))[0];cands=[]
            if lines is not None:
                for line in lines[:,0]:
                    x,y,u,v=line
                    if x>u:x,y,u,v=u,v,x,y
                    if u-x<60 or abs(y-v)>.6*(u-x) or max(y,v)>215:continue
                    l=np.cross([x,y,1],[u,v,1]);l/=np.linalg.norm(l[:2]);cands.append(dict(p=[float(x),float(y),float(u),float(v)],line=l.tolist()))
            # Label candidates so the same material edge can be selected without guessing the camera pose.
            cands.sort(key=lambda r:(r['p'][1]+r['p'][3])*.5)
            for idx,it in enumerate(cands):
                x,y,u,v=it['p'];col=(70,50,230) if idx%2==0 else (180,60,20);cv2.line(im,(round(x),round(y)),(round(u),round(v)),col,1);cv2.putText(im,str(idx),(round(.65*x+.35*u),round(.65*y+.35*v)-2),cv2.FONT_HERSHEY_SIMPLEX,.48,col,1,cv2.LINE_AA)
            cv2.putText(im,s+' '+str(f),(4,222),cv2.FONT_HERSHEY_SIMPLEX,.50,(5,20,220),1);bank[s+':'+str(f)]=dict(f=int(f),P=P.tolist(),C=C.tolist(),candidates=cands);row.append(im)
        mosaic.append(np.hstack(row))
    d=here/'support_boundary';d.mkdir(exist_ok=True)
    for j in range(0,len(mosaic),5):cv2.imwrite(str(d/(k+'-'+str(j)+'.jpg')),np.vstack(mosaic[j:j+5]))
    (d/(k+'.json')).write_text(json.dumps(bank))
    for cap in caps:cap.release()
if __name__=='__main__':
    for k in ['insert_the_flower_in_vase_right_arm','insert_the_flower_in_vase_left_arm','insert_the_markpen_in_penholder_right_arm','insert_the_markpen_in_penholder_left_arm','hang_the_cup_on_rack_right_arm','hang_the_cup_on_rack_left_arm']:collect(k)

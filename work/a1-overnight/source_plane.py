"""Triangulate the tabletop from matched natural texture under the original calibrated cameras."""
from pathlib import Path
import cv2, json, lmdb, pickle
import numpy as np
here=Path(__file__).resolve().parent
def inventory(k):
    p=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw'])
    with lmdb.open(str(p/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        for token,_ in tx.cursor():
            key=token.decode()
            if not any(w in key.lower() for w in ('pose','extrin','intrin','camera','rgb')):continue
            if len(key)>140 or any(c.isdigit() for c in key[-5:]):continue
            if 'object' in key:continue
            v=pickle.loads(tx.get(token));print(key,np.shape(v),flush=True)
if __name__=='__main__':inventory('insert_the_markpen_in_penholder_left_arm')

def triangulate(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw'])
    conf=json.loads((raw/'lmdb/info.json').read_text());names=[q.replace('_camera_params','') for q in conf if q.endswith('_camera_params')]
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        series=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(names),4,4)
    caps={s:cv2.VideoCapture(str(raw/('images.rgb.'+s)/'demo.mp4')) for s in names}
    dst=here/'rgb_support';dst.mkdir(exist_ok=True)
    witness=json.loads((here/'table_witness'/(k+'.json')).read_text());z0=witness['measured_table']
    sources={};sift=cv2.SIFT_create(nfeatures=2600,contrastThreshold=.018)
    for frac in [0.,.20,.45,.7,.94]:
        for j,s in enumerate(names):
            video=caps[s];f=int(frac*(len(series)-1));video.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=video.read()
            if not ok:continue
            C=series[f,j]@np.diag([1.,-1.,-1.,1.]);K=np.asarray(conf[s+'_camera_params']);gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            h,w=gray.shape;nominal=(1280,720) if s=='head' else (640,480);K[0]*=w/nominal[0];K[1]*=h/nominal[1]
            kp,desc=sift.detectAndCompute(gray,None);uv=np.array([pt.pt for pt in kp]);sources[s,f]=C,K,uv,desc
    for v in caps.values():v.release()
    frames=sorted({f for s,f in sources});out=[];match=cv2.BFMatcher();depths=[]
    def ratio(ab):return {m.queryIdx:m.trainIdx for pair in ab if len(pair)==2 for m,n in [pair] if m.distance<.73*n.distance}
    for ix,(l,(C,K,p,d)) in enumerate(sources.items()):
        for r,(B,J,s,v) in list(sources.items())[ix+1:]:
            if l[1]!=r[1] and (l[0]!=r[0] or abs(frames.index(l[1])-frames.index(r[1]))!=1):continue
            if d is None or v is None or np.linalg.norm(C[:3,3]-B[:3,3])<.045:continue
            fwd=ratio(match.knnMatch(d,v,k=2));back=ratio(match.knnMatch(v,d,k=2));pairs=[(i,j) for i,j in fwd.items() if back.get(j)==i]
            if len(pairs)<8:continue
            id1,id2=np.array(pairs).T;a=p[id1];b=s[id2];P=K@np.linalg.inv(C)[:3];Q=J@np.linalg.inv(B)[:3]
            pts=cv2.triangulatePoints(P,Q,a.T,b.T).T;pts/=pts[:,3:];x1=pts@P.T;x2=pts@Q.T
            errors=np.maximum(np.linalg.norm(x1[:,:2]/x1[:,2:]-a,axis=1),np.linalg.norm(x2[:,:2]/x2[:,2:]-b,axis=1))
            rays1=pts[:,:3]-C[:3,3];rays2=pts[:,:3]-B[:3,3];sin=np.linalg.norm(np.cross(rays1,rays2),axis=1)/(np.linalg.norm(rays1,axis=1)*np.linalg.norm(rays2,axis=1))
            keep=(errors<.9)&(x1[:,2]>.06)&(x2[:,2]>.06)&(sin>.09)&(abs(pts[:,2]-z0)<.065)
            xyz=pts[keep,:3];depths.extend(xyz.tolist());out.append(dict(pair=[list(l),list(r)],points=xyz.tolist()))
    p=np.array(depths).reshape(-1,3);best=[]
    if len(p):
        grid=np.arange(z0-.065,z0+.065,.0005);scores=[]
        for height in grid:
            sel=p[abs(p[:,2]-height)<.0025]
            # Rank by distinct 25 mm squares, so a single textured fixture cannot dominate the estimate.
            cell=np.unique(np.floor(sel[:,:2]/.025).astype(int),axis=0);scores.append(len(cell))
        for ix in np.argsort(scores)[::-1]:
            h=grid[ix];sel=p[abs(p[:,2]-h)<.0025]
            if not len(sel) or any(abs(b['height_m']-h)<.007 for b in best):continue
            votes=sum(any(abs(np.array(rec['points']).reshape(-1,3)[:,2]-h)<.0025) for rec in out);rng=np.ptp(sel[:,:2],axis=0)
            best.append(dict(height_m=float(np.median(sel[:,2])),cells=int(scores[ix]),matches=len(sel),pair_votes=int(votes),xy_span_m=rng.tolist()))
            if len(best)>=4:break
    rec=dict(task=k,raw=str(raw),cameras=names,nominal_render_height=z0,fixture_height=witness['witness_height'],candidates=best,matches=out)
    (dst/(k+'.json')).write_text(json.dumps(rec));print(k,best[:2],flush=True)
if __name__=='__main__':
    for p in sorted((here/'table_witness').glob('*.json')):
        try:triangulate(p.stem)
        except Exception:
            import traceback
            print(p.stem,traceback.format_exc(),flush=True)

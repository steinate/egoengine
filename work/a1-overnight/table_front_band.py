"""Reconstruct the blue-trimmed front edge of the tabletop in the source wrist movie."""
from source_plane import *
from scipy.optimize import least_squares

def projected(P,v):
    h,c,m=v
    X=np.array([[-.35,c-.35*m,h,1.],[.35,c+.35*m,h,1.]])
    q=X@P.T;l=np.cross(q[0],q[1]);return l/max(1e-8,np.linalg.norm(l[:2]))

def detect(img):
    # Extract boundaries between the original pale top and the blue painted lip.
    a=img.astype(float);B,G,R=a.transpose(2,0,1)
    blue=(B>R+14)&(B>G+3)&(B>55);pale=(np.min(a,2)>150)&(np.max(a,2)-np.min(a,2)<52)
    near=cv2.dilate(pale.astype('uint8'),np.ones((5,5),'uint8'))
    ed=cv2.Canny(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),12,45)
    near_blue=cv2.dilate(blue.astype('uint8'),np.ones((5,5),'uint8'))
    ok=((ed>0)&(near>0)&(near_blue>0)).astype('uint8')*255
    lines=cv2.HoughLinesP(ok,1,np.pi/720,28,minLineLength=48,maxLineGap=5)
    if lines is None:return []
    return [np.array([[x,y,1],[u,v,1]],float) for x,y,u,v in lines[:,0]]

def fit(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw']);conf=json.loads((raw/'lmdb/info.json').read_text());names=[n.removesuffix('_camera_params') for n in conf if n.endswith('_camera_params')]
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False) as db,db.begin() as tx:
        cams=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(names),4,4)
    K=np.array(conf['hand_right_camera_params']);j=names.index('hand_right');movie=cv2.VideoCapture(str(raw/'images.rgb.hand_right/demo.mp4'));samples=[]
    for f in range(0,len(cams),4):
        movie.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=movie.read();assert ok
        intr=K.copy();intr[0]*=img.shape[1]/640;intr[1]*=img.shape[0]/480;C=cams[f,j]@np.diag([1.,-1.,-1.,1.]);P=intr@np.linalg.inv(C)[:3];segs=detect(img)
        if segs:samples.append((f,P,np.array(segs),np.linalg.norm(C[:3,3])))
    movie.release()
    def consensus(v,tol):
        keep=[]
        for f,P,segs,_ in samples:
            err=np.max(abs(segs@projected(P,v)),axis=1);i=np.argmin(err)
            if err[i]<tol:keep.append((f,P,segs[i]))
        return keep
    def ranking(v):
        valid=consensus(v,3);return len(valid),len({f//35 for f,_,_ in valid})
    initial=[]
    for h in np.linspace(.99,1.18,12):
        for c in np.linspace(-.54,-.32,14):
            for m in [-.08,0.,.08]:
                v=np.array([h,c,m]);n,g=ranking(v)
                if n>=4:initial.append((n+2*g,v))
    def reg(rows,x):
        def residual(v):return np.concatenate([pix@projected(P,v) for f,P,pix in rows])
        return least_squares(residual,x,bounds=([.90,-.65,-.30],[1.26,-.23,.30]),loss='soft_l1',f_scale=.7)
    best=None
    for _,v in sorted(initial,key=lambda q:-q[0])[:40]:
        for tol in [5,3,2.5]:
            rows=consensus(v,tol)
            if len(rows)<3:break
            v=reg(rows,v).x
        rows=consensus(v,2.6)
        if len(rows)<3:continue
        times=[f for f,_,_ in rows];r=reg(rows,v);merit=(len({f//25 for f in times}),len(rows),-np.mean(r.fun**2))
        if best is None or merit>best[0]:best=merit,r,rows
    if best is None:raise ValueError('No supportable front-edge match')
    _,r,rows=best;checks=[]
    for group in sorted(set(f//32 for f,_,_ in rows)):
        hold=[row for row in rows if row[0]//32==group];train=[row for row in rows if row[0]//32!=group]
        if len(train)<4:continue
        t=reg(train,r.x);e=np.concatenate([s@projected(P,t.x) for f,P,s in hold]);checks.append([group,t.x.tolist(),np.sqrt(np.mean(e*e))])
    dst=here/'front_band';dst.mkdir(exist_ok=True);rec=dict(task=k,height_front_y_slope=r.x.tolist(),rms_px=np.sqrt(np.mean(r.fun*r.fun)),heldout=checks,observations=[(f,p.tolist()) for f,P,p in rows]);(dst/(k+'.json')).write_text(json.dumps(rec))
    cap=cv2.VideoCapture(str(raw/'images.rgb.hand_right/demo.mp4'));imgs=[]
    for i in np.unique(np.linspace(0,len(rows)-1,min(12,len(rows)),dtype=int)):
        f,P,pts=rows[i];cap.set(cv2.CAP_PROP_POS_FRAMES,f);_,im=cap.read();a,b=pts[:,:2].astype(int);cv2.line(im,tuple(a),tuple(b),(0,12,230),2);cv2.putText(im,str(f),(20,35),0,.8,(30,20,220),2);imgs.append(cv2.resize(im,(240,180)))
    cap.release()
    while len(imgs)%3:imgs.append(imgs[-1]*0)
    cv2.imwrite(str(dst/(k+'.jpg')),np.vstack([np.hstack(imgs[i:i+3]) for i in range(0,len(imgs),3)]));print(k,r.x,r.cost,len(rows),checks,flush=True)
if __name__=='__main__':fit('insert_the_flower_in_vase_right_arm')

"""Independently measure observed RGB motion at projected native moving-link features, with forward/backward rejection."""
from asset_identity import *
from mechanism import tp,mo
from scipy.ndimage import median_filter
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
def task(k, all_frames=False):
    d=D/k;src=json.loads((d/'source.json').read_text());fi=json.loads((d/'tracking.json').read_text());m=loadcache(fi['cache']);q=np.load(d/'q-tracked.npy');t=np.load(d/'trajectory.npz');root=root_series(t,k)
    old=Path(src['video']);side='left' if 'left_arm' in k else 'right';out={}
    for cam in ['head','hand_'+side]:
        loc=old if cam=='head' else old.parent.parent/('images.rgb.'+cam)/old.name
        if not loc.exists() or 'K_'+cam not in t:continue
        cap=cv2.VideoCapture(str(loc));W=480;H=round(W*cap.get(4)/cap.get(3));K=t['K_'+cam].copy();K[0]*=W/cap.get(3);K[1]*=H/cap.get(4);images=[]
        while True:
            ok,rgb=cap.read()
            if not ok:break
            images.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(W,H),interpolation=cv2.INTER_AREA))
        cap.release()
        if len(images)!=len(q):continue
        ext=t['camera2env_'+cam];Q=median_filter(q,3,mode='nearest') # competing curve, used only in a two-frame test
        alt=np.convolve(np.pad(q,(2,2),'edge'),[1/16,4/16,6/16,4/16,1/16],mode='valid')
        frames=[];n=len(q);ac=np.r_[0.,abs(np.diff(q,2)),0.];sel=np.unique(np.r_[np.linspace(0,n-2,35,dtype=int),np.clip(np.argsort(ac)[-34:],0,n-2)])
        if all_frames:sel=np.arange(n-1)
        for i in sel:
            rgb,mask,depth=render(m,root[i],K,ext[i],q[i],W,H)
            inside=cv2.erode((mask==2).astype('B')*255,np.ones((5,5),'B'))
            pts=cv2.goodFeaturesToTrack(images[i],maxCorners=120,qualityLevel=.007,minDistance=3,mask=inside)
            if pts is None or len(pts)<6:continue
            nxt,ok,_=cv2.calcOpticalFlowPyrLK(images[i],images[i+1],pts,None,winSize=(17,17),maxLevel=3)
            ret,back,_=cv2.calcOpticalFlowPyrLK(images[i+1],images[i],nxt,None,winSize=(17,17),maxLevel=3)
            use=(ok[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(ret[:,0]-pts[:,0],axis=1)<.7)
            p=pts[use,0];nxt=nxt[use,0]
            if len(p)<6:continue
            uv=p.round().astype(int);z=depth[uv[:,1],uv[:,0]];xyz=np.c_[(p[:,0]-K[0,2])/K[0,0]*z,-(p[:,1]-K[1,2])/K[1,1]*z,-z]
            local=tp(np.linalg.inv(root[i])@ext[i],xyz)/m['scale'];base=tp(np.linalg.inv(mo(m,q[i])),local)
            def predicted(delta):
                u=tp(np.linalg.inv(ext[i+1])@root[i+1],tp(mo(m,q[i]+delta),base)*m['scale']);return K[:2,2]+K[[0,1],[0,1]]*(u[:,:2]/u[:,2,None])*[-1,1]
            forecast=predicted(q[i+1]-q[i]);smoother=predicted(alt[i+1]-alt[i]);locked=predicted(0);d=forecast-locked;observed=nxt-locked;probe=(.005 if m['prism'] else .02);dir=(predicted(probe)-locked)/probe;length=(dir**2).sum(1)
            valid=length>(15 if m['prism'] else 4)**2
            if valid.sum()<6:continue
            dq=((dir*observed).sum(1)/np.maximum(length,1e-9))[valid];factor=1000 if m['prism'] else 180/np.pi
            outq=np.quantile(dq,[.25,.5,.75])*factor
            frames.append(dict(f=int(i),points=int(valid.sum()),recorded_relative_step=round(float(outq[1]),3),recorded_relative_iqr=[round(float(p),3) for p in outq[::2]],reconstruction_step=round(float(q[i+1]-q[i])*factor,3),median_error_original_px=round(float(np.median(np.linalg.norm(nxt[valid]-forecast[valid],axis=1))),3),median_error_filtered_px=round(float(np.median(np.linalg.norm(nxt[valid]-smoother[valid],axis=1))),3),median_native_displacement_px=round(float(np.median(np.linalg.norm(d[valid],axis=1))),3)))
            if all_frames:
                vec=dir[valid];obs=observed[valid];keep=np.linspace(0,len(vec)-1,min(len(vec),48),dtype=int)
                frames[-1]['projection_rate_px_per_unit']=(vec[keep]/factor).round(5).tolist()
                frames[-1]['observed_minus_static_px']=obs[keep].round(4).tolist()
        out[cam]=frames
    dest=HERE/('rgb_dense' if all_frames else 'rgb_motion');dest.mkdir(exist_ok=True);(dest/(k+'.json')).write_text(json.dumps(dict(key=k,unit='mm' if m['prism'] else 'degrees',matched_cad=m['asset'],observations=out)));print(k,{s:len(v) for s,v in out.items()},flush=True)
def safe(k):
    try:task(k)
    except Exception as e:print(k,repr(e),flush=True)
if __name__=='__main__':
    keys=[p.name for p in D.iterdir() if (p/'q-tracked.npy').is_file() and (p/'source.json').is_file()]
    with ProcessPoolExecutor(4) as ex:list(ex.map(safe,keys))

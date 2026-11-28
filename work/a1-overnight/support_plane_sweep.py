"""Estimate the tabletop from multiview texture and cast shadows at synchronized source frames."""
from support_camera_check import *
from itertools import combinations
from scipy.ndimage import gaussian_filter1d

def solve(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw']);conf=json.loads((raw/'lmdb/info.json').read_text());names=[q.removesuffix('_camera_params') for q in conf if q.endswith('_camera_params')]
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        cs=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(names),4,4)
    top=json.loads((here/'table_witness'/(k+'.json')).read_text());zref=top['measured_table'];raw_hulls=np.load(here/'native_hulls'/k/'world.npz');assets={}
    for obj in (top['object'],top['fixture']):
        verts=np.concatenate([p for name,p in raw_hulls.items() if name.startswith(obj+'_')]);T=np.load(here.parent/'a1-hoi-quality'/k/'objects'/obj/'field.npz')['T'];assets[obj]=(verts,T@np.linalg.inv(T[0]))
    # Uniform square patches on the central tabletop. They cover the same physical locations in each camera.
    x=(np.arange(256)-127.5)*.004;y=(np.arange(160)-79.5)*.004-.016;X,Y=np.meshgrid(x,y);levels=np.arange(zref-.080,zref+.081,.0025);N=len(cs);groups=[]
    caps=[cv2.VideoCapture(str(raw/('images.rgb.'+s)/'demo.mp4')) for s in names]
    for f in sorted(set(int(h*(N-1)) for h in [0,.10,.25,.46,.63,.86])):
        mats=[];obs=[]
        for ci,(name,cap) in enumerate(zip(names,caps)):
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
            H,W=img.shape[:2];cam=cs[f,ci]@np.diag([1.,-1.,-1.,1.]);K=np.asarray(conf[name+'_camera_params']).copy();sz=(1280,720) if name=='head' else (640,480);K[0]*=W/sz[0];K[1]*=H/sz[1];P=K@np.linalg.inv(cam)[:3];M=np.ones((H,W),np.uint8)
            for ob,(v,T) in assets.items():
                pts=(v@T[f,:3,:3].T+T[f,:3,3])@P[:,:3].T+P[:,3];pts=pts[pts[:,2]>.04]
                if len(pts)>2:
                    uv=np.int32(np.clip(pts[:,:2]/pts[:,2:],-2e4,2e4));cv2.fillConvexPoly(M,cv2.convexHull(uv),0)
            M=cv2.erode(M,np.ones((11,11),np.uint8));gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY);M[(gray<40)|(gray>251)]=0
            obs.append((gray,M));mats.append(P)
        def patches(d):return d.reshape(10,16,16,16).transpose(0,2,1,3).reshape(160,256)
        scores={p:[] for p in combinations(range(3),2)}
        for z0 in levels:
            vals=[];masks=[]
            for P,(im,mask) in zip(mats,obs):
                sc=P[2,0]*X+P[2,1]*Y+P[2,2]*z0+P[2,3];u=((P[0,0]*X+P[0,1]*Y+P[0,2]*z0+P[0,3])/sc).astype('f');v=((P[1,0]*X+P[1,1]*Y+P[1,2]*z0+P[1,3])/sc).astype('f')
                gray=cv2.remap(im,u,v,cv2.INTER_LINEAR).astype('f');good=cv2.remap(mask,u,v,cv2.INTER_NEAREST).astype(bool)&(sc>.08);masks.append(patches(good));vals.append(patches(gray))
            for pair in scores:
                i,j=pair;valid=masks[i]&masks[j];count=valid.sum(1);den=np.maximum(1,count);a,b=vals[i],vals[j];d1=(a-(a*valid).sum(1)[:,None]/den[:,None])*valid;d2=(b-(b*valid).sum(1)[:,None]/den[:,None])*valid;s1=(d1*d1).sum(1);s2=(d2*d2).sum(1)
                corr=(d1*d2).sum(1)/np.maximum(1e-6,np.sqrt(s1*s2));corr[(count<195)|(np.minimum(s1,s2)/den<3.2**2)]=np.nan;scores[pair].append(corr)
        for pair,values in scores.items():
            mat=np.asarray(values);picks=[]
            for tile,profile in enumerate(mat.T):
                well=np.flatnonzero(np.isfinite(profile))
                if len(well)<18:continue
                idx=well[np.argmax(profile[well])]
                if idx not in well[2:-2] or not 3<idx<len(levels)-4 or profile[idx]<.79:continue
                dist=abs(well-idx);near=well[(dist>=4)&(dist<=8)];far=well[dist>8]
                if len(near)<3 or not len(far):continue
                if profile[idx]-np.median(profile[near])<.055 or profile[idx]-np.max(profile[far])<.025:continue
                picks.append(dict(tile=tile,x_m=float(x[tile%16*16+8]),y_m=float(y[tile//16*16+8]),height_m=float(levels[idx]),ncc=float(profile[idx])))
            groups.append(dict(frame=f,pair=[names[ii] for ii in pair],measurements=picks))
    for c in caps:c.release()
    # Require agreement across physical patches, camera pair and wrist poses rather than image pixel count.
    allobs=[dict(**p,pair=tuple(g['pair']),frame=g['frame']) for g in groups for p in g['measurements']]
    clusters=[]
    for h in levels:
        sel=[r for r in allobs if abs(r['height_m']-h)<.004];tiles=set(r['tile'] for r in sel);pairs=set(r['pair'] for r in sel);ff=set(r['frame'] for r in sel)
        if not tiles:continue
        clusters.append((len(tiles)*min(2,len(pairs))*min(3,len(ff)),h,sel))
    chosen=max(clusters,key=lambda c:(c[0],len(c[2]))) if clusters else (0,0,[])
    points=chosen[2];hs=[d['height_m'] for d in points];rec=dict(key=k,method='calibrated synchronized 64-mm texture and cast-shadow patches outside the CAD silhouettes; normalized correlation',data=groups,candidate_m=float(np.median(hs)) if hs else None,separate_patches=len(set(d['tile'] for d in points)),camera_pairs=len(set(d['pair'] for d in points)),synchronized_times=len(set(d['frame'] for d in points)),measurements=len(points),all_modes=[(round(float(h),4),int(score)) for score,h,_ in sorted(clusters,reverse=True)[:4]])
    d=here/'support_sweep';d.mkdir(exist_ok=True);(d/(k+'.json')).write_text(json.dumps(rec));print(k,{s:v for s,v in rec.items() if s!='data'},flush=True)
if __name__=='__main__':
    for p in sorted((here/'native_hulls').iterdir()):
        if p.is_dir():solve(p.name)

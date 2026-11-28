"""Compare original multiple-camera burner and knob contours under a shared scale, preserving the recorded base pose."""
from asset_identity import *
from scipy.ndimage import distance_transform_edt
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
def operator(im):
    if im.ndim==3:im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    light=cv2.createCLAHE(clipLimit=3.,tileGridSize=(6,6)).apply(im);blur=cv2.GaussianBlur(light,(3,3),.8)
    return cv2.Canny(blur,27,75)>0
def run_key(k):
    d=D/k;t=np.load(d/'trajectory.npz');q=np.load(d/'q-tracked.npy');root=root_series(t,k);metadata=json.loads((d/'source.json').read_text());bank=D/'meshes'/('hearth_'+k.split('_')[2]);data={};side='left' if 'left_arm' in k else 'right';other='right' if side=='left' else 'left';fs=np.unique(np.r_[0,len(q)//6,len(q)//3,len(q)//2])
    for cam in ['head','hand_'+side,'hand_'+other]:
        if 'camera2env_'+cam not in t:continue
        for f in fs:
            row=view(d,t,cam,int(f))
            if not row:continue
            rgb,K,C=row;edges=operator(rgb);data[cam,int(f)]=(rgb,K,C,edges,distance_transform_edt(~edges))
    results=[]
    for path in sorted(bank.glob('*.npz')):
        m=loadcache(path);nom=m['scale']
        for factor in [.79,.84,.89,.94,.98,1.,1.03,1.07,1.12,1.18,1.24]:
            m['scale']=nom*factor;stats={}
            for (cam,f),(rgb,K,C,ed,D0) in data.items():
                h,w=ed.shape;shade,mask,depth=render(m,root[f],K,C,q[f],w,h);inside=mask>0;region=cv2.erode(inside.astype(np.uint8),np.ones((3,3),np.uint8))>0
                if region.sum()<500:continue
                near=(mask==2);knob=cv2.dilate(near.astype(np.uint8),np.ones((19,19),np.uint8))>0
                native=operator(shade)&region;dn=distance_transform_edt(~native);use=region&(cv2.dilate(native.astype(np.uint8),np.ones((19,19),np.uint8))>0)
                if native.sum()<38:continue
                def loss(a):return float(np.minimum(a,8.).mean()) if len(a) else 8.
                u=loss(D0[native]);v=loss(dn[ed&use]);x=loss(D0[native&knob]);y=loss(dn[ed&knob&use]);score=.48*u+.32*v+.12*x+.08*y if near.sum()>20 else .62*u+.38*v
                stats[cam+':'+str(f)]=round(score,4)
            med=lambda keys:float(np.median([y for x,y in stats.items() if x.split(':')[0] in keys])) if any(x.split(':')[0] in keys for x in stats) else 8.
            scores=[med(['head']),med(['hand_'+side]),med(['hand_'+other])]
            results.append(dict(asset=path.stem,scale_factor=factor,views=stats,separate=scores,cost=float(np.mean([y for y in scores if y!=8.])) if min(scores)!=8 else 8.))
    ordered=sorted(results,key=lambda q:q['cost']);out=HERE/'stove_match'/k;out.mkdir(parents=True,exist_ok=True);(out/'scores.json').write_text(json.dumps(ordered))
    best=[];seen=set()
    for r in ordered:
        if r['asset'] not in seen:best.append(r);seen.add(r['asset'])
    print(k,[(r['asset'],r['scale_factor'],round(r['cost'],2)) for r in best[:5]],flush=True)
    for (cam,f),(rgb,K,C,ed,D0) in data.items():
        if f not in [0,fs[2]]:continue
        cards=[label(rgb,'source '+cam+' f'+str(f))]
        for r in best[:7]:
            m=loadcache(bank/(r['asset']+'.npz'));m['scale']*=r['scale_factor'];shade,mask,depth=render(m,root[f],K,C,q[f],rgb.shape[1],rgb.shape[0]);edge=operator(shade)&(mask>0);view0=rgb.copy();view0[edge]=(.28*rgb[edge]+[70,165,0]).clip(0,255).astype('uint8');cards.append(label(view0,r['asset']+' x'+str(r['scale_factor'])))
        cv2.imwrite(str(out/(cam+'-'+str(f)+'.jpg')),np.vstack([np.hstack(cards[:4]),np.hstack(cards[4:])]))
def safe(k):
    try:run_key(k)
    except Exception:
        import traceback
        print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(safe,[k.name for k in D.glob('rotate_the*') if (k/'tracking.json').is_file()]))

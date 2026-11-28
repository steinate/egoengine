"""Validate knob identity on a held-out wrist frame, then verify matched stove geometry across episodes."""
from knob_landmarks import *
from scipy.spatial import cKDTree
import hashlib
observ={'right':(79,np.array([158.,121.])), 'left':(75,np.array([180.,143.]))}
def main():
    out=HERE/'stove_heldout';out.mkdir(exist_ok=True);full={}
    for k,(side,a,b) in marks.items():
        d=D/k;t=np.load(d/'trajectory.npz');roots=root_series(t,k);q=np.load(d/'q-tracked.npy');score=json.loads((HERE/'stove_match'/k/'landmarks.json').read_text());bank=D/'meshes'/('hearth_'+side);f,truth=observ[side];cam='hand_'+side
        rgb,K,C=view(d,t,cam,f);rows=[];cards=[]
        for opt in score['candidates']:
            path=bank/(opt['asset']+'.npz');m=loadcache(path);scale=m['scale']*opt['factor'];m['scale']=scale;shade,mask,dep=render(m,roots[f],K,C,q[f],rgb.shape[1],rgb.shape[0]);uv=np.array(np.where(mask==2))[::-1].T
            if not len(uv):continue
            # Use the visible knob mask only. Rotation-axis position is independently projected from the CAD.
            seen=(np.percentile(uv,5,axis=0)+np.percentile(uv,95,axis=0))*.5
            X=np.linalg.inv(C)@roots[f];v=m['v'][m['g']];xyz=(np.quantile(v,[.03,.97],axis=0).mean(0)*scale)@X[:3,:3].T+X[:3,3];pixel=K[:2,2]+K[[0,1],[0,1]]*xyz[:2]/xyz[2]*[-1,1]
            err=float(np.linalg.norm(seen-truth));hash0=hashlib.sha256(np.round(m['v'],6).tobytes()).hexdigest()
            rec=dict(asset=opt['asset'],full_geometry_hash=hash0,head_two_knob_rms_px=opt['rms'],factor_from_head=opt['factor'],wrist_mask_center_px=seen.tolist(),wrist_axis_proxy_px=pixel.tolist(),observed_center_px=truth.tolist(),wrist_err_px=err,area=len(uv))
            if opt['paired']:
                rr=rgb.copy();contours,_=cv2.findContours((mask==2).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(rr,contours,-1,(40,240,70),1);cv2.circle(rr,tuple(np.rint(truth).astype(int)),3,(0,0,230),-1);cv2.circle(rr,tuple(np.rint(seen).astype(int)),4,(240,210,0),1);cards.append((opt['rms']+.12*err,label(rr,opt['asset']+' head %.1f wrist %.1f'%(opt['rms'],err))))
            rows.append(rec)
        full[k]=rows;best=[z[1] for z in sorted(cards,key=lambda u:u[0])[:6]];cv2.imwrite(str(out/(side+'.jpg')),np.vstack([np.hstack(best[:3]),np.hstack(best[3:])]))
    right,left=[full[k] for k in marks];pairs=[]
    for x in right:
        for y in left:
            if x['full_geometry_hash']==y['full_geometry_hash']:pairs.append(dict(right=x,left=y,score=x['head_two_knob_rms_px']+y['head_two_knob_rms_px']+.15*(x['wrist_err_px']+y['wrist_err_px'])))
    pairs.sort(key=lambda r:r['score']);(out/'ranking.json').write_text(json.dumps(dict(tasks=full,pairs=pairs)));print([(r['right']['asset'],r['left']['asset'],round(r['score'],2),round(r['right']['wrist_err_px'],1),round(r['left']['wrist_err_px'],1)) for r in pairs[:6]],flush=True)
if __name__=='__main__':main()

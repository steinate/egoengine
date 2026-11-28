"""Fit one static CAD placement to independent knob silhouettes and held-out left/right asset geometry."""
from stove_heldout import *
from mechanism import tp,mo
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
# Calibrated image pixel outlines of the active cap, traced on the released photographs.
profiles={
 'left':([123,94,150,124],[135,100,225,201],[249,108]),
 'right':([198,67,227,97],[118,83,201,171],[86,85])}
def solve(k):
 side=marks[k][0];other='right' if side=='left' else 'left';d=D/k;t=np.load(d/'trajectory.npz');root=root_series(t,k);angle=np.load(d/'q-tracked.npy')
 cfg=json.loads((HERE/'stove_heldout/colour'/(side+'.json')).read_text());rows=[];bb0,bb1,unused=profiles[side]
 for candidate in cfg['rows']:
    m=loadcache(D/'meshes'/('hearth_'+side)/(candidate['name']+'.npz'));name=m['asset'];inactive=None;aa=m['v'];act=m['v'][m['g']];act=act[ConvexHull(act).vertices];ref=act.mean(0)
    for f in (D/'meshes'/('hearth_'+other)).glob('*.npz'):
        o=loadcache(f)
        if aa.shape==o['v'].shape and np.allclose(aa,o['v'],atol=1e-6) and np.linalg.norm(ref-o['v'][o['g']].mean(0))>.01:
            inactive=o['v'][o['g']];inactive=inactive[ConvexHull(inactive).vertices];break
    if inactive is None:continue
    cameras=[]
    for cam,f in [('head',0),('hand_'+side,observ[side][0])]:
        im,K,C=view(d,t,cam,f);M=np.linalg.inv(C)@root[f];cameras.append((K,M,tp(mo(m,angle[f]),act)))
    def project(p,cam,vert):
        fac,dx,dy,dz,yaw=p;K,M,_=cameras[cam];R=Rotation.from_rotvec([0,0,yaw]).as_matrix();v=tp(M,(vert*m['scale']*fac)@R.T+[dx,dy,dz]);v[:,1:]*=-1;uv=v@K.T;return uv[:,:2]/np.maximum(.001,uv[:,2:])
    def box(p,ix,vert):
        uv=project(p,ix,vert);return np.r_[uv.min(0),uv.max(0)]
    def residual(p):
        l,r=[box(p,i,cameras[i][2]) for i in [0,1]];other=box(p,0,inactive);return np.r_[(l-bb0),.65*(r-bb1),2*((other[:2]+other[2:])/2-unused),p[1:4]*80,p[4]*10,(p[0]-1)*3]
    fit=least_squares(residual,[1.,0,0,0,0],bounds=([.64,-.075,-.075,-.06,-.1],[1.35,.075,.075,.06,.1]),diff_step=.001,max_nfev=100)
    p=fit.x;views=[];ms=m.copy();ms['scale']*=p[0];A=np.eye(4);A[:3,:3]=Rotation.from_rotvec([0,0,p[4]]).as_matrix();A[:3,3]=p[1:4]
    for cam,f in [('head',0),('hand_'+side,observ[side][0]),('hand_'+side,max(0,observ[side][0]-20))]:
        orig,K,C=view(d,t,cam,f);shade,mask,_=render(ms,root[f]@A,K,C,angle[f],orig.shape[1],orig.shape[0]);can=cv2.Canny(shade,48,118);can[~(mask>0)]=0;uv=np.where(can);out=orig.copy();out[uv]=.38*out[uv]+np.array([65,224,35])[None,:]*.62
        knob=np.uint8(mask==2)*255;cont,_=cv2.findContours(knob,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(out,cont,-1,(50,165,240),1);views.append(label(out,candidate['name']))
    row=dict(name=candidate['name'],asset=name,registration=p.tolist(),residual_px=residual(p).tolist(),rms_px=float(np.mean(residual(p)[:10]**2)**.5));rows.append((row,views))
 out=HERE/'stove_heldout/profiles';out.mkdir(exist_ok=True)
 rows.sort(key=lambda t:t[0]['rms_px']);(out/(side+'.json')).write_text(json.dumps([t[0] for t in rows]))
 for ix,cam in enumerate(('head','wrist','heldout')):
    ims=[cv2.resize(t[1][ix],(270,180)) for t in rows];ims.extend([np.full_like(ims[0],255) for _ in range(-len(ims)%4)]);cv2.imwrite(str(out/(side+'-'+cam+'.jpg')),np.vstack([np.hstack(ims[j:j+4]) for j in range(0,len(ims),4)]))
 print(side,[(t[0]['name'],round(t[0]['rms_px'],2)) for t in rows[:5]],flush=True)
if __name__=='__main__':
 for k in marks:solve(k)

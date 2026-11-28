"""Suppress recorded high-frequency motion in directions that keep the finger contacts feasible."""
import sys
jobs=sys.argv[1:]
from plan import *
from accel import get
from scipy.ndimage import minimum_filter1d
def glide(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);s=c['s'];sk=c['sk'];w=c['wr'];b,e=c['b'],c['e'];O=c['O'];F=c['F'];N=len(x);W=g[:,w].copy();orig=W.copy();T=c['T'];pts=np.stack([sk.points(m) for m in g])
    centre=np.r_[F['centers'][abs(F['z']*1000-c['mid']).argmin()],c['mid']*.001];pivot=O[:,:3,:3]@centre+O[:,:3,3]
    # Compensate twist about the neck axis. Other small rotations pivot about the
    # contacts so the wrist can absorb source shake without pulling pads off the neck.
    sm=average_rotation(W[:,:3,:3],3.);rv=R.from_matrix(sm@W[:,:3,:3].transpose(0,2,1)).as_rotvec();axis=O[:,:3,2];ax=(rv*axis).sum(1)[:,None]*axis;lim=lambda y,n:y*np.minimum(1,n/np.maximum(1e-9,np.linalg.norm(y,axis=1)))[:,None]
    rv=lim(rv-ax,np.deg2rad(2.3))+lim(ax,np.deg2rad(1.0 if c['water'] else 4.5));R1=R.from_rotvec(rv).as_matrix()
    est=pivot+(R1@(W[:,:3,3]-pivot)[:,:,None]).squeeze(-1);delta=gaussian_filter1d(W[:,:3,3],2.6,axis=0,mode='nearest')-est
    dz=(delta*axis).sum(1)[:,None]*axis;delta=lim(delta-dz,.0012)+lim(dz,.0038)
    scales=np.ones(N);scales[:b]=0;scales[e:]=0
    def displacement(f,a):
        rot=R.from_rotvec(rv[f]*a).as_matrix();dp=pivot[f]+rot@(orig[f,:3,3]-pivot[f])+a*delta[f]-orig[f,:3,3]
        return rot,dp
    def good(f,a):
        rot,dp=displacement(f,a);q=(pts[f]-orig[f,:3,3]*1000)@rot.T+(orig[f,:3,3]+dp)*1000
        if not contact(q,sk,c['tree'],np.linalg.inv(T[f]),'opposition')[0]:return False
        row=sample(c,q,f)
        if min(row[:3])<8 or row[5]<=0 or (row[6:]>0).sum()<3 or (c['water'] and row[4]<=0):return False
        p=(q*.001-T[f,:3,3])@T[f,:3,:3];depth=-float(c['tree'].compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min())*1000
        return depth<3.75
    for f in range(b,e):
        for a in [1.,.65,.35,.15,0.]:
            if a==0 or good(f,a):break
        scales[f]=a
    filt=minimum_filter1d(scales,5);scales=np.minimum(scales,gaussian_filter1d(filt,2))
    for f in range(b,e):
        a=scales[f]
        if a>.001 and not good(f,a):a=0
        Q,dp=displacement(f,a);W[f,:3,3]+=dp;W[f,:3,:3]=Q@W[f,:3,:3]
    # Match release velocity to the actual last held step with a compact decaying correction.
    if e+6<N:
        t=np.arange(1,min(15,N-e)+1);m=e-1+t;v0=W[e-1,:3,3]-W[e-2,:3,3];v1=orig[e,:3,3]-orig[e-1,:3,3];res=(W[e-1,:3,3]-orig[e-1,:3,3])
        W[m,:3,3]+=np.exp(-(t/4.5)**2)[:,None]*(res+(v0-v1)*t[:,None])*.8
    changed=np.max(abs(W-orig),axis=(1,2))>1.e-7
    if changed.any():
        y=x[changed].copy();realize(y,g[changed],s,W[changed]);x[changed]=y
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),contact_compliance=dict(translation_lateral_mm=1.2,translation_axial_mm=3.8,angular_swing_deg=2.3,accepted_mean=float(scales[b:e].mean())),world_motion_before=get(c,c['z']),world_motion_after=get(c,dict(z,local=x)),smoothness_after=movement(c,x));(d/'config.json').write_text(json.dumps(cfg));print(k,cfg['world_motion_after']['Hand'],flush=True)
for k in jobs:glide(k)

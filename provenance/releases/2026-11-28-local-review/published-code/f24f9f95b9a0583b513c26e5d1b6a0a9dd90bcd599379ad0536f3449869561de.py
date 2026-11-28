"""Swivel the resting hand about its opposed pads when a cube rolls on a table edge."""
from cube_screen import *
from cube_rollout import clear_support
from scipy.ndimage import maximum_filter1d
import shutil
def run(k,s,source):
 c=Stack(k,s);base=c.out;src=base/source;o=base/'support'/'pivot';o.mkdir(parents=True,exist_ok=True);c.out=o
 for suf in ['grip.npz','open.npz']:shutil.copy(src/(s+'-'+suf),o)
 x=np.load(src/'worker.npz')['local'].copy();W=c.z['world_transform'];G=fk(x,parents,W);v=whole_skin(G,c.sk);f=np.arange(len(x));F=c.O[f.clip(0,c.b-1)];T=F[c.a-35];z=(c.obj@T[:3,:3].T+T[:3,3])[:,2].min();vv=v[:,:,2].min(1)
 needed=maximum_filter1d(np.maximum(0,z+.002-vv),7)*ease((f-c.a+68)/16)*ease((c.b+16-f)/16);ii=np.flatnonzero(needed>.00001);gr=np.load(o/(s+'-grip.npz'));axis=mv(F[:,:3,:3],gr['normals'][0]);pivot=mv(F[:,:3,:3],gr['targets'][0]*.001)+F[:,:3,3]
 ang=np.zeros(len(x));choices=np.deg2rad(np.arange(-56,57,2.));scores=[]
 for rad in choices:
    Q=axisrot([1,0,0],0) if False else R.from_rotvec(axis[ii]*rad).as_matrix();V=(v[ii]-pivot[ii,None])@tr(Q)+pivot[ii,None];h=(V[:,:,2].min(1)-z)*1000;d=c.field.query(V,ii)*1000
    # Minimize worst table and object intersection while retaining thumb and index support.
    contact=np.sort(np.stack([abs(d[:,p]).min(1) for p in c.pads[:3]],1),axis=1)[:,-2];scores.append(np.maximum(0,1.2-h)*3+np.maximum(0,-d.min(1)-4)*.75+np.maximum(0,contact-2.7)*.65+abs(rad)*.5)
 ang[ii]=choices[np.argmin(scores,axis=0)];ang=smooth(ang,3.3,axis=0,mode='nearest')
 Q=R.from_rotvec(ang[:,None]*axis).as_matrix();u=jids(s)[0];cl=parents[u];P=G[:,cl,:3,:3];x[:,u,:3,:3]=tr(P)@Q@P@x[:,u,:3,:3];x[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),mv(Q-np.eye(3),G[:,u,:3,3]-pivot))
 x=clear_support(c,x);G=fk(x,parents,W);v=whole_skin(G,c.sk);q,bad=limits(x,G,s);ff=np.arange(c.a,c.b);dep=-c.field.query(v[ff],ff).min(1)*1000
 m=dict(input=source,angle_range_deg=np.rad2deg([ang.min(),ang.max()]).tolist(),table_gap_mm=float((v[c.a-35:c.b,:,2].min()-z)*1000),depth=float(dep.max()),p95=float(np.percentile(dep,95)),bad=int(bad.sum()),cross=int(hits_all(G,c.sk).sum()),motion=motion(G,x)[s],trials=[])
 for force in [0.,2.,4.,6.,8.]:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'metrics.json').write_text(json.dumps(m));print(m['angle_range_deg'],m['table_gap_mm'],m['depth'],[(r['max_carry_rotation_deg'],r['object_rise_mm']) for r in m['trials']],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

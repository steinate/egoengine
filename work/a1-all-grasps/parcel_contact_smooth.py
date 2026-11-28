"""Smooth the Worker arm around the conveyor parcel, preserving the object-relative grasp."""
from lock import *
from grade import joint_limits
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
KEY='pick_the_package_on_conveyor'
BASE='finalfit'
CONTACT=356
def smooth(values,sigma):
    return gaussian_filter1d(values,sigma,axis=0,mode='nearest')
def average_rotation(mats,sigma):
    # Project the local weighted average onto SO(3), without Euler wraparound.
    u,_,v=np.linalg.svd(smooth(mats,sigma))
    u[:,:,-1]*=np.linalg.det(u@v)[:,None]
    return u@v
def mix(A,B,w):
    return A@Rotation.from_rotvec(Rotation.from_matrix(A.transpose(0,2,1)@B).as_rotvec()*w[:,None]).as_matrix()
def metrics(local,world):
    G=fk(local,prior['parents'],world);result={}
    for bone in ['Clavicle','Upperarm','Forearm','Hand']:
        j=names.index('L_'+bone);m=local[:,j,:3,:3];p=G[:,j,:3,3]*1000
        rv=Rotation.from_matrix(m[:-1].transpose(0,2,1)@m[1:]).as_rotvec()*180/np.pi
        result[bone]={}
        for label,start,end in [('approach',314,356),('contact',350,366),('lift',356,416),('full',0,len(local)-1)]:
            result[bone][label]=dict(step_deg=round(float(np.linalg.norm(rv[start:end],axis=1).max()),3),angular_accel_deg_f2=round(float(np.linalg.norm(np.diff(rv[start:end],axis=0),axis=1).max()),3),linear_accel_mm_f2=round(float(np.linalg.norm(np.diff(p[start:end+1],axis=0,n=2),axis=1).max()),3))
    return result
def solve(sigma,label):
    src=folder/BASE/KEY;z=dict(np.load(src/'worker.npz'));local=z['local'].copy();world=z['world_transform'];g=fk(local,prior['parents'],world);frames=np.arange(len(g))
    ids=[names.index('L_'+b) for b in ('Clavicle','Upperarm','Forearm','Hand')];W=g[:,ids[-1]].copy()
    box=np.load(run/'a1-hoi-quality'/KEY/'objects/package_0/field.npz')['T']
    rel=np.linalg.inv(box)@W;pre=rel.copy()
    pre[:,:3,3]=smooth(rel[:,:3,3],4)
    pre[:,:3,:3]=average_rotation(rel[:,:3,:3],4)
    # Slow the approach in package coordinates and match the carried pose before the parcel lifts.
    # Keep the last part of approach outside the target using the previous approach offset.
    hold=rel[CONTACT+2];start=CONTACT-20
    initial=pre[start,:3,3];t=np.clip((frames-start)/(CONTACT-start),0.,1.);s=ease(t)
    velocity=(pre[start+1,:3,3]-pre[start-1,:3,3])*.5
    for f in range(start,CONTACT):
        pre[f,:3,3]=initial+(hold[:3,3]-initial)*s[f]+velocity*(CONTACT-start)*t[f]*(1-t[f])**3
    pre[start:CONTACT,:3,:3]=mix(np.repeat(pre[start:start+1,:3,:3],CONTACT-start,axis=0),np.repeat(hold[None,:3,:3],CONTACT-start,axis=0),s[start:CONTACT])
    w=ease((frames-284)/24);goal=box@pre;goal[CONTACT:]=W[CONTACT:]
    goal[:,:3,:3]=mix(W[:,:3,:3],goal[:,:3,:3],w);goal[:,:3,3]=W[:,:3,3]+(goal[:,:3,3]-W[:,:3,3])*w[:,None]
    for j in ids:local[:,j,:3,:3]=mix(local[:,j,:3,:3],average_rotation(local[:,j,:3,:3],sigma),w)
    reference=fk(local,prior['parents'],world);realize(local,reference,'L',goal)
    out=folder/label/KEY;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=local))
    achieved=fk(local,prior['parents'],world)[:,ids[-1]];ee=np.linalg.norm(achieved[CONTACT:,:3,3]-W[CONTACT:,:3,3],axis=1)*1000
    m=metrics(local,world);lim=joint_limits(out/'worker.npz')
    cfg=dict(parent_variant=BASE,source_sha256=sha(src/'worker.npz'),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),smoothing_sigma_frames=sigma,contact_frame=CONTACT,material_approach_frames=[start,CONTACT],arm_blend_frames=[284,308],before=metrics(z['local'],world),after=m,closed_grasp_wrist_error_max_mm=float(ee.max()),limits=lim)
    (out/'config.json').write_text(json.dumps(cfg));print(label,lim,'wrist mm',round(ee.max(),3),[(n,m[n]['contact']['step_deg'],m[n]['lift']['step_deg']) for n in m],flush=True)
if __name__=='__main__':
    for s in [3,5,8,12]:solve(s,'parcel_smooth_'+str(s))

"""Join validated block carries to the independently screened two-hand tray grasp."""
from qualification import *
from carry_probe import build
from mesh_parts import extract
from support_test import run_one
from scipy.spatial.transform import Rotation
K='stack_the_boxes_left_right'
V='overnight_loaded_tray'
def compose():
    block=worker_path(K,'overnight_block_transfer')
    tray=worker_path(K,'overnight_carry_hand')
    z=dict(np.load(block)); t=dict(np.load(tray)); x=z['local'].copy(); y=t['local']
    assert np.array_equal(z['world_transform'],t['world_transform'])
    windows=specs[K]['windows']; a=max(w['end_exclusive'] for w in windows if w['object']!='place_object')
    b=min(w['start'] for w in windows if w['object']=='place_object')
    assert b-a>10
    u=np.linspace(0.,1.,b-a+1); u=u**3*(10+u*(-15+6*u))
    r=x[a:b+1,:,:3,:3]; s=y[a:b+1,:,:3,:3]
    axis=Rotation.from_matrix((r.transpose(0,1,3,2)@s).reshape(-1,3,3)).as_rotvec().reshape(len(u),-1,3)
    x[a:b+1,:,:3,:3]=r@Rotation.from_rotvec((axis*u[:,None,None]).reshape(-1,3)).as_matrix().reshape(r.shape)
    x[a:b+1,:,:3,3]+=(y[a:b+1,:,:3,3]-x[a:b+1,:,:3,3])*u[:,None,None]
    x[b:]=y[b:]
    assert np.array_equal(x[:a],z['local'][:a]) and np.array_equal(x[b:],y[b:])
    dst=folder/V/K;dst.mkdir(parents=True,exist_ok=True); np.savez_compressed(dst/'worker.npz',**dict(z,local=x))
    (dst/'config.json').write_text(json.dumps(dict(task=K,episode=plan[K]['episode'],parents={str(p):sha(p) for p in (block,tray)},source_block_until=a,source_tray_from=b,blend='quintic in native joint local coordinates',worker_sha256=sha(dst/'worker.npz'),solver_sha=sha(__file__))))
    build(K,V)
    p=HERE/'airborne'/V/K/'1';first,last=read(p/'meta.json')['frames']; kwargs={}
    for j in (0,2):
        tri,T=extract(K,j); kwargs['T'+str(j)]=T[first:last]
    np.savez_compressed(p/'cargo.npz',**kwargs)
    evaluate(K,V);assess((V,K));run_one((K,V));print(K,summarize(K,V)['geometry_reasons'],flush=True)
if __name__=='__main__':compose()

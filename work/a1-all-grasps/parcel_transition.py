"""Constrain the smoothed approach to the previously accepted surface approach corridor."""
from parcel_clearance import *
def solve_corridor(param):
    amount,sigma=param;v=f'parcel_corridor_{amount}_{sigma}';src=folder/'parcel_soft_contact'/KEY
    z=dict(np.load(src/'worker.npz'));base=dict(np.load(folder/BASE/KEY/'worker.npz'))
    x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);j=names.index('L_Hand');W=G[:,j].copy()
    old=fk(base['local'],prior['parents'],base['world_transform'])[:,j];idx=np.arange(len(x))
    box=np.load(run/'a1-hoi-quality'/KEY/'objects/package_0/field.npz')['T'];rel=np.linalg.inv(box)@old
    filt=rel.copy();filt[:,:3,3]=smooth(rel[:,:3,3],sigma);filt[:,:3,:3]=average_rotation(rel[:,:3,:3],sigma);sm=box@filt
    # A tighter corridor on final approach preserves the already audited finger approach direction and clearance.
    gain=1-(1-amount*.01)*ease((idx-336)/12)
    gain*=1-ease((idx-353)/3);s=ease((idx-286)/22)
    W[:,:3,3]=old[:,:3,3]+(sm[:,:3,3]-old[:,:3,3])*(s*gain)[:,None]
    W[:,:3,:3]=mix(old[:,:3,:3],sm[:,:3,:3],s*gain);W[CONTACT:]=old[CONTACT:]
    realize(x,G,'L',W);dest=folder/v/KEY;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    (dest/'config.json').write_text(json.dumps(dict(parent='parcel_soft_contact',approach_filter_sigma=sigma,final_approach_smoothing_percent=amount,worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__))))
    qualify(KEY,v);review(KEY,v)
    from accept import check
    print(v,check(KEY,v),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(solve_corridor,[(amount,sigma) for amount in [0,35,65,95] for sigma in [2,4]]))

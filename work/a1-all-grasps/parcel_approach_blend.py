"""Blend wrist alignment into the constrained approach independently from its translation."""
from parcel_transition import *
def solve_roll(args_):
    mix_weight,push_mm=args_;variant=f'parcel_align_{mix_weight}_{push_mm}'
    parent=folder/'parcel_corridor_95_4'/KEY;z=dict(np.load(parent/'worker.npz'));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);j=names.index('L_Hand');target=G[:,j].copy()
    landing=dict(np.load(folder/'parcel_landing'/KEY/'worker.npz'));land=fk(landing['local'],prior['parents'],landing['world_transform'])[:,j]
    f=np.arange(len(G));weights=((f>=346)&(f<CONTACT)).astype(float)*mix_weight*.01
    target[:,:3,:3]=mix(target[:,:3,:3],land[:,:3,:3],weights)
    normal=target[:,:3,3]-np.load(run/'a1-hoi-quality'/KEY/'objects/package_0/field.npz')['T'][:,:3,3]
    normal[:,2]=0;w=ease((f-340)/10)*(1-ease((f-352)/4))
    target[:,:3,3]+=(unit(normal)+np.array([0,0,.8]))*(w*push_mm*.001)[:,None]
    realize(x,G,'L',target);out=folder/variant/KEY;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(parent='parcel_corridor_95_4',orientation_reference='parcel_landing',orientation_weight=mix_weight*.01,release_clearance_mm=push_mm,worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__))))
    qualify(KEY,variant);review(KEY,variant)
    from accept import check
    print(variant,check(KEY,variant),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(solve_roll,[(w,p) for w in [60,100] for p in [0,3,6]]))

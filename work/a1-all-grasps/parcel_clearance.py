"""Use a raised approach to the contact pose, then preserve the source wrist throughout transport."""
from parcel_contact_smooth import *
from review import review
from gate import qualify
from concurrent.futures import ProcessPoolExecutor
def fit(spec):
    variant,height=spec;v='parcel_clear_'+variant+'_'+str(height);src=folder/variant/KEY
    base=dict(np.load(folder/BASE/KEY/'worker.npz'));z=dict(np.load(src/'worker.npz'));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);frame=np.arange(len(x));widx=names.index('L_Hand')
    W=G[:,widx].copy();old=fk(base['local'],prior['parents'],base['world_transform'])[:,widx]
    # Clearance eases out by first sustained contact. The source grip already follows the object.
    up=ease((frame-300)/26)*(1-ease((frame-345)/12));W[:,2,3]+=up*height*.001
    W[CONTACT:]=old[CONTACT:]
    realize(x,G,'L',W);dest=folder/v/KEY;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    cfg=dict(parent=variant,parent_config=read(src/'config.json'),clearance_mm=height,solver_sha256=sha(__file__),worker_sha256=sha(dest/'worker.npz'))
    (dest/'config.json').write_text(json.dumps(cfg));qualify(KEY,v);review(KEY,v)
    from accept import check
    print(v,check(KEY,v),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(fit,[(v,h) for v in ['parcel_soft_contact','parcel_smooth_3'] for h in [15,27,42]]))

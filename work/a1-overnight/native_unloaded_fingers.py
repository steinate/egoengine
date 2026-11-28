"""Open a single off-load finger around the actual self-intersection while preserving every loaded frame."""
from native_grip_apply import *
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

def refine(k, parent='overnight_native_rollout'):
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy()
    variant='overnight_native_unloaded'
    audit=read(folder/parent/(k+'.json'))
    for side in 'LR':
        records=audit['cross'][side]
        if not records:continue
        n=len(x);free=np.ones(n,dtype=bool)
        for e in specs[k]['windows']:
            if e['side'][0].upper()==side:
                free[e['start'] if 'start' in e else e['begin']:e['end_exclusive'] if 'end_exclusive' in e else e['end']]=False
        hits=[f for f,pair in records if free[f]]
        if not hits:continue
        from scipy.ndimage import distance_transform_edt
        mask=np.zeros(n);mask[hits]=1
        mask=gaussian_filter1d(maximum_filter1d(mask,7),1.9)*ease(np.minimum(distance_transform_edt(free)/6.,1.))
        mask[~free]=0.
        sample=np.flatnonzero(mask>.01);tests=np.array(sorted(set(hits)|set(sample[::3])))
        ds={int(d) for f,pairs in records if free[f] for p in pairs for d in p}
        sk=skins[side];sign=1 if side=='R' else -1
        best=None
        for d in sorted(ds):
            bones=[names.index(side+'_'+DIGITS[d]+str(j)) for j in (1,2,3)]
            moves=qmc.Sobol(4,scramble=True,seed=311+d).random_base2(7)*2-1
            moves=np.vstack((np.zeros((1,4)),moves))*np.array([.44,.37,.5,.27])
            for par in moves:
                rv=np.zeros((3,3));rv[0]=par[:3];rv[1:,2]=par[3]*np.array([1.,.66])
                y=x[tests].copy();y[:,bones,:3,:3]=y[:,bones,:3,:3]@Rotation.from_rotvec((mask[tests,None,None]*rv).reshape(-1,3)).as_matrix().reshape(-1,3,3,3)
                G=fk(y,prior['parents'],z['world_transform']);cross=sum(len(crossings(sk.points(g),sk,g,side)) for g in G)
                value=50*cross+np.linalg.norm(rv)
                if best is None or value<best[0]:best=(value,d,bones,rv)
        _,d,bones,rv=best
        before=x[~free].copy()
        x[:,bones,:3,:3]=x[:,bones,:3,:3]@Rotation.from_rotvec((mask[:,None,None]*rv).reshape(-1,3)).as_matrix().reshape(-1,3,3,3)
        assert np.array_equal(before,x[~free])
        print(k,side,DIGITS[d],best[0],flush=True)
        cfg=dict(side=side,digit=DIGITS[d],blend=mask.tolist(),local_rotvec=rv.tolist(),fixed_loaded_frames=int((~free).sum()))
    out=folder/variant/k;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'),correction=cfg)))
    evaluate(k,variant);assess((variant,k));audit_part((k,variant));run_one((k,variant));prepare(k,variant);print(k,summarize(k,variant)['geometry_reasons'],flush=True)

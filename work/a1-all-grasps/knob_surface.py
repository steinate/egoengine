"""Relieve actual exterior CAD collisions locally without changing the earlier torque trajectory."""
from trajectory import *
from passive_probe import export
k='rotate_the_left_hearth_right_arm_clockwise';side='R';wr=names.index('R_Hand');sk=skins[side]
row=specs[k];geo=Geometry(run,dict(row['input'],key=k));e=row['windows'][0];a=e['start'];b=e['end_exclusive']
directions=np.r_[np.zeros((1,3)),unit(np.asarray([d for d in product((-1,0,1),repeat=3) if d!=(0,0,0)]))]
for donor in ('knob-0.57-0.0','knob-0.63-0.0'):
    src=folder/donor/k;z=dict(np.load(src/'worker.npz'));g=fk(z['local'],prior['parents'],z['world_transform']);tree=target_for(geo,e,z);G=g[:,wr];bad=read(folder/'gates'/donor/(k+'.json'))['events'][0]['penetration']
    for sigma in (.65,1.75,3.0):
        delta=np.zeros((len(g),3))
        for lo,hi in bad:
            for f in range(max(a-20,lo-3),min(b,hi+4)):
                sc,M=tree(f);P=sk.points(g[f]);u=P*.001@M[:3,:3].T+M[:3,3]
                ds=sc.compute_signed_distance(tensor(u),nthreads=1,nsamples=3).numpy()*1000
                if ds.min()>-2:continue
                # Search nearest displacement that clears the deepest skin points,
                # retaining thumb opposition and minimizing change in grip preload.
                off=np.concatenate([directions[:1],*(directions[1:]*d for d in (1,2.5,4,6,8,12,16,22))])
                loss=field_cost(sc,M,P,off,sk,'free' if f<a else 'opposition')+.14*(off**2).sum(1)
                delta[f]=off[np.argmin(loss)]
        dd=gaussian_filter1d(delta,sigma,axis=0)
        W=G.copy();W[:,:3,3]+=dd*.001;x=z['local'].copy();realize(x,g,side,W)
        lab=donor+'-cad'+str(sigma);out=folder/lab/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
        (out/'config.json').write_text(json.dumps(dict(key=k,source=donor,outward_mm=dd.tolist(),sigma=sigma,worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__))))
        os.environ.update(GRIP_MOTION=str(out/'worker.npz'),GRIP_OUTPUT=str(folder/'force_trials'/lab),GRIP_VARIANT=lab);export(k,'knob')

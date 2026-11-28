"""Install completed SPIDER controls into the exact source timebase and audit each approach and release."""
from cup_table_fit import *
from finger_coordination import audit
from cup_handle_faces import measure
from carry_probe import build
from cup_grasp_dynamics import PARENT
VERSION='overnight_cups_spider_full'

def stitch():
    src,z,_,eq,h=setup(v=PARENT);world=z['world_transform'];x=z['local'].copy();f=np.arange(len(x))
    records=[]
    for j,e in enumerate(specs[K]['windows']):
        a,b=e['begin'],e['end'];s=e['side'];stat=HERE/'spider_worker_full'/K/s
        r=read(stat/'result.json');assert len(r['iterations'])==3 and r['whole_airborne'] and r['strict_geometry']
        pp=worker_path(K,r['parent']);assert sha(pp)==r['parent_sha256'];pz=dict(np.load(pp));w=pz['world_transform'];assert np.array_equal(w,world)
        path=stat/'controls.npz';q=np.load(path);g0=fk(pz['local'],prior['parents'],world);l,end=r['frame_range'];ii=np.clip(f,l,end)-l
        assert np.array_equal(q['frames'],np.arange(l,end+1));sol=q['local'];solG=fk(sol,prior['parents'],world if world.ndim==2 else world[l:end+1])
        armj=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];dig=[names.index(s+'_'+n+str(i)) for n in DIGITS for i in (1,2,3)]
        for m in armj+dig:x[:,m]=pz['local'][:,m]
        use=ease((f-a+27)/27)*ease((b+26-f)/27);wrist=armj[3];W=g0[:,wrist];relative=np.linalg.inv(W[l:end+1])@solG[:,wrist]
        toward=W.copy();toward[:,:3,3]+=(W[:,:3,:3]@(relative[ii,:3,3]*use[:,None])[...,None])[...,0];toward[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(relative[ii,:3,:3]).as_rotvec()*use[:,None]).as_matrix()
        g=fk(x,prior['parents'],world);realize(x,g,s,toward)
        for m in dig:
            original=pz['local'][:,m,:3,:3];corr=original[l:end+1].transpose(0,2,1)@sol[:,m,:3,:3]
            x[:,m,:3,:3]=original@R.from_rotvec(R.from_matrix(corr[ii]).as_rotvec()*use[:,None]).as_matrix()
        # Preserve the actual fitted controls on the tested frames exactly.
        for m in armj+dig:x[l:end+1,m]=sol[:,m]
        gg=fk(x,prior['parents'],world);ds=np.stack([depth(skins[s].points(g)*.001,eq,h) for g in gg])
        records.append(dict(side=s,parent=r['parent'],parent_sha256=sha(pp),optimizer=r,controls_sha256=sha(path),table_min_mm=-float(ds.max()*1000),coordination=audit(x,prior['rest'],names,s,a,b)))
    dest=folder/VERSION/K;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    rec=dict(parent=PARENT,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),events=records)
    (dest/'config.json').write_text(json.dumps(rec));evaluate(K,VERSION);assess((VERSION,K));audit_part((K,VERSION));measure(VERSION);run_one((K,VERSION));r=summarize(K,VERSION);build(K,VERSION)
    passes=True
    for event in records:
        trials=event['optimizer']['iterations'][-1]
        passes &= all(t['physics']['passed'] and t['physics']['peak_normal_per_contact_N']<25 and not t['self_crossing_frames'] for t in [trials['nominal'],trials['low_friction']])
        passes &= event['table_min_mm']>=0 and event['coordination']['failed_frames']==0
    print('episode',r['geometry_reasons'],'eligible for visual review',passes,flush=True)
    if passes and not r['geometry_reasons']:render(K,VERSION)

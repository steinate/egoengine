"""Test a late exterior approach and bounded native fingertip preload during unsupported lifts."""
from trajectory import *
from passive_probe import export
for k in ('insert_the_markpen_in_penholder_left_arm','insert_the_flower_in_vase_left_arm','hang_the_cup_on_rack_left_arm'):
    v=choose(k) if 'choose' in globals() else None
    if v is None:
        from accept import choose
        v=choose(k)
    src=folder/('candidate' if v=='after' else v)/k;z=dict(np.load(src/'worker.npz'));row=specs[k];e=row['windows'][0];s='L';a=e['start'];b=e['end_exclusive'];fr=np.arange(len(z['local']));sk=skins[s]
    g=fk(z['local'],prior['parents'],z['world_transform']);wr=names.index(s+'_Hand');W=g[:,wr];P=sk.points(g[a]);pads=(P[sk.tip[0]].mean(0)+P[sk.tip[1]].mean(0))*.5
    exterior=unit(W[a,:3,3]*1000-pads);exterior=unit(exterior+np.array([0.,0.,.35]));target=target_for(Geometry(run,dict(row['input'],key=k)),e,z)
    for d,deg in ((20,3),(45,3),(45,6),(70,6),(45,10),(70,10)):
        x=z['local'].copy();new=W.copy();pre=ease((fr-a+80)/32)*(1-ease((fr-a+16)/16))
        new[:,:3,3]+=exterior*d*.001*pre[:,None];realize(x,g,s,new)
        # For the actual rig, choose the native flexion sign that closes the
        # thumb-to-digit distance at this contact, separately for each digit.
        active=ease((fr-a+8)/8)*ease((b+7-fr)/8);f=(a+b)//2;fix={}
        for digit in DIGITS[:3]:
            ranks=[]
            for sign in (1,-1):
                xt=x[f:f+1].copy()
                for j,m in ((1,.45),(2,1.),(3,.6)):
                    ix=names.index(s+'_'+digit+str(j));xt[:,ix,:3,:3]=xt[:,ix,:3,:3]@R.from_rotvec([0.,0.,np.deg2rad(sign*deg*m)]).as_matrix()
                G=fk(xt,prior['parents'],z['world_transform']);Q=sk.points(G[0])
                tip=0 if digit=='Thumb' else (1 if digit=='Index' else 2);other=1 if digit=='Thumb' else 0
                ranks.append((np.linalg.norm(Q[sk.tip[tip]].mean(0)-Q[sk.tip[other]].mean(0)),sign))
            sign=min(ranks)[1];fix[digit]=sign
            for j,m in ((1,.45),(2,1.),(3,.6)):
                ix=names.index(s+'_'+digit+str(j));x[:,ix,:3,:3]=x[:,ix,:3,:3]@R.from_rotvec(active[:,None]*np.array([0,0,np.deg2rad(sign*deg*m)])).as_matrix()
        label=f'preload-{d}-{deg}';out=folder/label/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
        (out/'config.json').write_text(json.dumps(dict(key=k,source=v,exterior=exterior.tolist(),pregrasp_mm=d,preload_deg=deg,flexion_sign=fix,worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__))))
        os.environ.update(GRIP_MOTION=str(out/'worker.npz'),GRIP_OUTPUT=str(folder/'free_trials'/label),GRIP_VARIANT=label);export(k,None)

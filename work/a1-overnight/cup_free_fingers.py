"""Refit unloaded ring and little fingers without displacing the three cup-bearing pads."""
from cup_table_fit import *
from finger_coordination import audit
from scipy.stats import qmc
from carry_probe import build
VERSION='overnight_cups_free_fingers'
PARENT='overnight_cups_clearance_1'

def fit():
    src,z,g,eq,h=setup(v=PARENT);x=z['local'].copy();world=z['world_transform'];recipes=[]
    for j,e in enumerate(specs[K]['windows']):
        a,b,s=e['begin'],e['end'],e['side'];base=x.copy();sk=skins[s]
        before=audit(base,prior['rest'],names,s,a,b)
        if not before['failed_frames']:
            recipes.append(dict(side=s,before=before,after=before,action='retain'));continue
        js=[names.index(s+'_'+d+str(i)) for d in ('Ring','Pinky') for i in (1,2,3)]
        tri,T=extract(K,j);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
        # Bound each MCP/PIP/DIP separately, and keep the little finger close to the ring finger.
        trials=qmc.Sobol(8,seed=19,scramble=True).random_base2(10)
        sign=1 if s=='R' else -1
        joint=np.empty((len(trials),6,3,3))
        row=np.c_[20+trials[:,0]*45,38+trials[:,1]*42,22+trials[:,2]*38]
        little=row+(trials[:,3:6]-.5)*22
        for d,angles in enumerate((row,little)):
            for i in range(3):
                q=R.from_rotvec(np.eye(3)[2]*np.deg2rad(sign*angles[:,i,None])).as_matrix()
                if i==0:q=R.from_rotvec(np.eye(3)[0]*np.deg2rad((trials[:,6+d,None]-.5)*25)).as_matrix()@q
                joint[:,d*3+i]=prior['rest'][js[d*3+i],:3,:3]@q
        indices=np.unique(np.r_[a,np.linspace(a,b-1,7,dtype=int),b-1]);options=[]
        for i in range(len(trials)):
            y=base[indices].copy();y[:,js,:3,:3]=joint[i];review=audit(y,prior['rest'],names,s,0,len(y))
            if review['failed_frames']:continue
            gs=fk(y,prior['parents'],world if world.ndim==2 else world[indices])
            free=np.concatenate(sk.digit[3:]);P=np.stack([sk.points(gg)[free]*.001 for gg in gs])
            td=depth(P,eq,h).max()*1000
            if td>-.15:continue
            Q=(P-T[indices,None,:3,3])@T[indices,:3,:3]
            distances=tree.compute_signed_distance(tensor(Q.reshape(-1,3)),nsamples=3,nthreads=1).numpy();pen=-distances.min()*1000
            if pen>2.8:continue
            if any(crossings(sk.points(gg),sk,gg,s) for gg in gs[::3]):continue
            options.append((max(pen,0)+.3*max(td+1,0)+.01*abs(row[i,1]-60),i))
        if not options:raise RuntimeError('No coordinated finger placement clears the support and vessel')
        f=np.arange(len(x));weight=ease((f-a+28)/28)*ease((b+27-f)/28)
        selected=None
        for _,i in sorted(options)[:18]:
            y=base.copy()
            for jj,bone in enumerate(js):
                relative=base[:,bone,:3,:3].transpose(0,2,1)@joint[i,jj]
                y[:,bone,:3,:3]=base[:,bone,:3,:3]@R.from_rotvec(weight[:,None]*R.from_matrix(relative).as_rotvec()).as_matrix()
            gs=fk(y,prior['parents'],world);fs=np.flatnonzero(weight>0)
            gap=min(-depth(sk.points(gs[f])*.001,eq,h).max()*1000 for f in fs)
            if gap<0:continue
            if any(crossings(sk.points(gs[f]),sk,gs[f],s) for f in fs):continue
            selected=y;info=dict(side=s,before=before,after=audit(y,prior['rest'],names,s,a,b),MCP_PIP_DIP_deg=[row[i].tolist(),little[i].tolist()],local_rotations=joint[i].tolist(),joints=js,blend_frames=28,min_table_clearance_mm=gap)
            print('verified fingers',s,gap,info['after'],flush=True);recipes.append(info);break
        if selected is None:raise RuntimeError('Candidates failed the all-frame skin test')
        x=selected
    dest=folder/VERSION/K;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    cfg=dict(parent=PARENT,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),finger_prior_sha256=sha(HERE/'finger_coordination.py'),events=recipes)
    (dest/'config.json').write_text(json.dumps(cfg));evaluate(K,VERSION);assess((VERSION,K));audit_part((K,VERSION));run_one((K,VERSION));q=summarize(K,VERSION);build(K,VERSION)
    print('postcheck',q['geometry_reasons'],flush=True)
    if not q['geometry_reasons']:render(K,VERSION)

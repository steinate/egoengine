"""Pair verified supporting hands, clear the contact onset, and redistribute finger flexion with fixed pad sites."""
from cup_table_fit import *
from finger_coordination import audit,CUP_LIMITS,angles
from cup_handle_faces import measure
from scipy.optimize import least_squares
from carry_probe import build
PARENT='overnight_cups_clearance_1'
V='overnight_cups_supported_pair'

def fit():
    k=K;src,z,_,eq,h=setup(v=PARENT);x=z['local'].copy();world=z['world_transform'];frames=np.arange(len(x));records=[]
    for j,e in enumerate(specs[k]['windows']):
        s=e['side'];a,b=e['begin'],e['end'];f=(a+b)//2;sk=skins[s];sg=1 if s=='R' else -1
        material=worker_path(k,'overnight_cups_handle_load_pinch3') if j==0 else HERE/'cup_supported_seeds'/k/'R/26.npz'
        zk=np.load(material);assert np.array_equal(world,zk['world_transform'])
        arm=[names.index(s+'_'+t) for t in ('Clavicle','Upperarm','Forearm','Hand')];digits=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        x[:,arm+digits]=zk['local'][:,arm+digits]
        g=fk(x,prior['parents'],world);tri,T=extract(k,j);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));base=x.copy()
        ww=g[:,arm[-1]].copy()
        # Keep fingertip sites fixed wherever there is clearance. Lift only the penetrated approach frames.
        dep=np.array([depth(sk.points(G)*.001,eq,h).max() for G in g]);lift=np.maximum(0,dep+.00045);lift=np.maximum(lift,gaussian_filter1d(maximum_filter1d(lift,9),2));ww[:,2,3]+=lift
        realize(x,g,s,ww)
        correction=[]
        if j==1:
            for di,digit in enumerate(DIGITS[1:]):
                J=[names.index(s+'_'+digit+str(kk)) for kk in (1,2,3)]
                ref=x[f:f+1].astype(float);gref=fk(ref,prior['parents'],world if world.ndim==2 else world[f])[0]
                rest=prior['rest'][J,:3,:3];rel=rest.transpose(0,2,1)@ref[0,J,:3,:3];mcp=R.from_matrix(rel[0]).as_euler('XYZ')
                theta=np.r_[np.rad2deg(mcp[0]),angles(ref,prior['rest'],names,s)[0,di]]
                if abs(theta[3]-.68*theta[2])<25:continue
                P=sk.points(gref);ids=sk.tip[di+1];local=(P[ids]*.001-T[f,:3,3])@T[f,:3,:3]
                hit=tree.compute_closest_points(tensor(local),nthreads=1)['points'].numpy();dist=np.linalg.norm(local-hit,axis=1)*1000
                selected=ids[np.argsort(dist)[:14]];weights=1.2 if dist.min()<3.5 else .18
                def matrices(q):
                    v=np.deg2rad(q);rx=R.from_rotvec(np.eye(3)[0]*v[0]).as_matrix()
                    bend=R.from_rotvec(np.eye(3)[2]*v[1:,None]*sg).as_matrix();bend[0]=rx@bend[0]
                    return rest@bend
                def objective(q):
                    y=ref.copy();y[0,J,:3,:3]=matrices(q);gg=fk(y,prior['parents'],world if world.ndim==2 else world[f])[0]
                    err=(sk.points(gg)[selected]-P[selected])
                    return np.r_[weights*err.mean(0),.1*weights*(err-err.mean(0)).ravel(),.025*(q-theta),3.5*max(0,abs(q[3]-.68*q[2])-23),.2*max(0,q[1]-85)]
                opt=least_squares(objective,theta.clip([-19,-3,-2,-2],[19,93,99,81]),bounds=([-19,-3,-2,-2],[19,93,99,81]),diff_step=.001,max_nfev=100)
                R1=matrices(opt.x);old=x[:,J,:3,:3].copy();delta=old.transpose(0,1,3,2)@R1;w=ease((frames-a+28)/28)*ease((b+26-frames)/27)
                rv=R.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(len(x),3,3)
                x[:,J,:3,:3]=old@R.from_rotvec((rv*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(len(x),3,3,3)
                correction.append(dict(digit=digit,original_deg=theta.tolist(),final_deg=opt.x.tolist(),contact_vertex_ids=selected.tolist(),residual=float(np.linalg.norm(objective(opt.x)[:3]))))
        shoulder=None
        if s=='R':
            from girdle_trajectory import project
            g=fk(x,prior['parents'],world);shoulder=project(x,g,world,s,natural=True,polish=True,steps=400)
        g=fk(x,prior['parents'],world);dd=np.array([depth(sk.points(G)*.001,eq,h).max() for G in g])
        rec=dict(source=str(material),source_sha256=sha(material),side=s,lift_m=lift.tolist(),min_table_mm=-float(dd.max()*1000),joint_refit=correction,shoulder=shoulder,four_fingers=audit(x,prior['rest'],names,s,a,b));records.append(rec)
        print(s,rec['min_table_mm'],rec['four_fingers']['failed_frames'],correction,flush=True)
    dest=folder/V/k;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x))
    (dest/'config.json').write_text(json.dumps(dict(parent=PARENT,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),events=records)))
    evaluate(k,V);assess((V,k));audit_part((k,V));measure(V);run_one((k,V));r=summarize(k,V);build(k,V)
    print('episode gate',r['geometry_reasons'],flush=True)
    if not r['geometry_reasons'] and all(e['min_table_mm']>=0 and not e['four_fingers']['failed_frames'] for e in records):render(k,V)

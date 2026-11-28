"""Redistribute elbow-plane rotation, humeral twist and forearm pronation against the jacket envelope."""
from body_path import *
from arm_branch import angles
from grade import limits
from parts import audit_part
from support_test import run_one as support
from scipy.spatial import cKDTree
from skin_branches import descendant_groups,aggregate_skin
V='overnight_skinned_elbow'
def distance(pts,G):
    q=(pts-G[:3,3])@G[:3,:3]@shape['chest'].T;lv=shape['z'];h=np.clip((q[...,2]-lv[0])/(lv[1]-lv[0]),0,len(lv)-1.00001);lo=h.astype(int);u=h-lo;bd=shape['support'][lo]*(1-u[...,None])+shape['support'][lo+1]*u[...,None]
    return np.maximum.reduce(((q[...,:2]@normals.T-bd).max(-1),lv[0]-q[...,2],q[...,2]-lv[-1]))*1000
def arm_fit(k,parent,sides="LR"):
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();N=len(x);fr=np.arange(N);cfg={};old=summarize(k,parent)
    for s in sides:
        G=fk(x,prior['parents'],z['world_transform']);arm=[names.index(s+'_'+bone) for bone in ['Upperarm','Forearm','Hand']];u,e,w=arm;mat=mesh_model(s,'forearm');clear=clearance([mat],G,s,skip=2)[0]
        if clear.min()>-7 and not any(t in old['geometry_reasons'] for t in ('关节总角超限','手或前臂进入躯干')):continue
        o=G[:,u,:3,3];el=G[:,e,:3,3];wr=G[:,w,:3,3];parentRot=G[:,prior['parents'][u],:3,:3];rest=prior['rest'][arm,:3,:3].transpose(0,2,1);lim=np.array([limits(names[i])[0] for i in arm]);upr=unit(el-o);fore=unit(wr-el);pole=unit(wr-o)
        knots=np.unique(np.r_[0,np.arange(0,N,5),N-1]);states=np.array([(a,b,c) for a in np.arange(-164,165,12) for b in np.arange(-85,86,17) for c in np.arange(-95,96,19)]+[(0,0,0)]);gam=np.deg2rad(states);tree=cKDTree(states);dis,nei=tree.query(states,k=78)
        def rotation(i,t):
            S=R.from_rotvec(t[...,0,None]*pole[i]).as_matrix();U=S@R.from_rotvec(t[...,1,None]*upr[i]).as_matrix()@G[i,u,:3,:3];F=S@R.from_rotvec(t[...,2,None]*fore[i]).as_matrix()@G[i,e,:3,:3];E0=(S@(el[i]-o[i])[...,None])[...,0]+o[i]
            return np.stack([parentRot[i].swapaxes(-1,-2)@U,U.swapaxes(-1,-2)@F,F.swapaxes(-1,-2)@G[i,w,:3,:3]],axis=-3),E0,U,F
        all_cost=[];foremat=mat[::max(1,mat.shape[0]//48)].toarray().reshape(-1,len(names),4);groups=descendant_groups(prior['parents'],u,e,w)
        neutral=(G[0,names.index('R_Upperarm'),:3,3]-G[0,names.index('L_Upperarm'),:3,3]);neutral[2]=0;neutral=unit(neutral)*(1 if s=='R' else -1)
        for i in knots:
            local,ep,uu,ff=rotation(i,gam);q=angles(rest@local);v0=np.maximum(0,q-lim+1.25)
            wu,old_u,lu=aggregate_skin(foremat,G[i],groups[0],u)
            we,old_e,le=aggregate_skin(foremat,G[i],groups[1],e)
            base=foremat.reshape(len(foremat),-1)@G[i,:,:3,:].transpose(0,2,1).reshape(-1,3)-old_u-old_e
            if i in (knots[0],knots[len(knots)//2]):
                branch=len(states)//3;test=x[i:i+1].copy();test[0,arm,:3,:3]=local[branch]
                weight=z['world_transform'];weight=weight if weight.ndim==2 else weight[i:i+1]
                solved=fk(test,prior['parents'],weight)[0]
                expected=foremat.reshape(len(foremat),-1)@solved[:,:3,:].transpose(0,2,1).reshape(-1,3)
                predicted=base+lu@uu[branch].T+wu[:,None]*o[i]+le@ff[branch].T+we[:,None]*ep[branch]
                assert np.max(abs(expected-predicted))<2e-5,(k,s,i,np.max(abs(expected-predicted)))
            intr=[]
            for h in range(0,len(states),128):
                g1=uu[h:h+128];g2=ff[h:h+128];E1=ep[h:h+128];p=base+lu@g1.transpose(0,2,1)+wu[:,None]*o[i]+le@g2.transpose(0,2,1)+we[None,:,None]*E1[:,None];intr.extend(distance(p,G[i,spine]).min(1))
            intr=np.array(intr);inward=1000*((ep-o[i])@neutral);eff=np.sum(states**2*[.0008,.0012,.0011],axis=1)
            val=9*np.maximum(0,3-intr)**2+12*np.sum(v0*v0,axis=1)+.06*np.sum(np.maximum(0,q-lim+13)**2,axis=1)+.006*np.maximum(0,-inward-12)**2+eff;all_cost.append(val)
        cs=np.stack(all_cost);prev=cs[0];back=[];edgecost=.09*dis**2
        for row in cs[1:]:
            stage=prev[nei]+edgecost;arg=stage.argmin(1);idx=nei[np.arange(len(nei)),arg];back.append(idx);prev=row+stage[np.arange(len(nei)),arg]
        path=[int(prev.argmin())]
        for step in back[::-1]:path.append(int(step[path[-1]]))
        path=states[path[::-1]];full=gaussian_filter1d(np.column_stack([np.interp(fr,knots,t) for t in path.T]),1.05,axis=0)
        local,_,_,_=rotation(fr,np.deg2rad(full));x[:,arm,:3,:3]=local;gg=fk(x,prior['parents'],z['world_transform']);drift=np.linalg.norm(gg[:,w,:3,3]-wr,axis=1).max()
        if drift>.00015:raise ValueError('wrist changed unexpectedly '+str(drift))
        cfg[s]=dict(frames=knots.tolist(),branch_deg=path.tolist(),maximum_wrist_displacement_mm=float(drift*1000),old_min_mm=float(clear.min()),new_min_mm=float(clearance([mat],gg,s)[0].min()))
    if not cfg:return
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=parent,worker_sha256=sha(out/'worker.npz'),parent_sha256=sha(src),solver_sha256=sha(__file__),arms=cfg,branch_model_sha=sha(HERE/'skin_branches.py'),root_offset_m=(z['world_transform'][...,:3,:3]@(x[:,int(np.flatnonzero(prior['parents']<0)[0]),:3,3]-np.load(specs[k]['input']['worker'])['local'][:,int(np.flatnonzero(prior['parents']<0)[0]),:3,3])[...,None])[0,:,0].tolist())))
    evaluate(k,V);assess((V,k));audit_part((k,V));q=summarize(k,V);support((k,V))
    if 'microwave' in k:
        from appliance import audit
        from appliance_witness import check
        audit(k,V);check(k,V)
    if k.startswith('close_the_microwave'):
        from door_pressure import measure
        measure(k,V)
    if k.startswith('push_the_storagefurniture'):
        from drawer_free import measure
        measure(k,V)
    print(k,parent,q['geometry_reasons'],[(s,round(v['new_min_mm'],2)) for s,v in cfg.items()],flush=True)
def solve(k):
    candidates=[]
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        q=read(f);v=q['variant']
        if v==V or v.startswith('overnight_matched') or not any(d['severe'] for d in [q['body']['Lforearm'],q['body']['Rforearm']]):continue
        rest=[r for r in q['geometry_reasons'] if r not in ('手或前臂进入躯干','关节总角超限')];score=120*len(rest)+.2*q['miss']+1.5*max(0,max(q['world_accel_p99'].values())-11)+2*max(0,max(e['relative_accel_p99'] or 0 for e in q['events'])-7)
        if any(d['severe'] for d in [q['body']['Lhand'],q['body']['Rhand']]):score+=45
        proof=HERE/'appliance_witness'/v/(k+'.json')
        if proof.is_file():score+=.04*sum(len(fs) for fs in read(proof)['intersections'].values())
        candidates.append((score,v))
    if candidates:arm_fit(k,min(candidates)[1])
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    keys=['open_the_microwave_part2','open_the_microwave_part1','store_the_toothbrushes_part1','store_the_toothbrushes_part2','organize_the_glues_language','organize_the_teaboxes_language','open_the_microwave_from_scratch','push_the_storagefurniture_right_arm_top','flip_the_package_on_conveyor','sort_the_rubbish_1l2r','watering_plants_right_arm']
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))

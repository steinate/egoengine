"""Distribute wrist orientation over elbow swivel and forearm pronation while maintaining the hand transform."""
from qualification import *
from lock import fingers,R,ease
from grade import limits
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
import os
V=os.environ.get('A1_ARM_BRANCH','overnight_arm_branch')
def angles(A):return np.rad2deg(np.arccos(np.clip((np.trace(A,axis1=-2,axis2=-1)-1)/2,-1,1)))
def solve(k):
    if plan[k]['freeze'] or plan[k]['variant'] in ('registered_drawer','outward_push'):return
    pool=[v for v in ('overnight_patch','overnight_bounded_body','overnight_tail','overnight_polish','overnight_contact','overnight_material','overnight_affordance','overnight_surface',plan[k]['variant']) if (HERE/'checks'/v/(k+'.json')).exists()]
    if V=='overnight_pronation' and worker_path(k,'overnight_arm_branch').exists():pool=['overnight_arm_branch']
    if not pool:return
    if 'overnight_patch' in pool:pool=['overnight_patch']
    def rate(v):
        q=summarize(k,v);r=list(q['geometry_reasons']);uncorrected=[s for s in r if s not in ('指间相交','关节总角超限')]
        return 24*len(uncorrected)+2*len(r)+.2*q['miss']+.15*max(q['world_accel_p99'].values())
    base=min(pool,key=rate);bq=summarize(k,base);r=bq['geometry_reasons']
    if not set(r).intersection({'指间相交','关节总角超限'}):return
    src=worker_path(k,base);z=dict(np.load(src));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);n=len(G);rest=prior['rest'];fr=np.arange(n);config={}
    for s in 'LR':
        U,E,W=[names.index(s+'_'+t) for t in ('Upperarm','Forearm','Hand')];C=prior['parents'][U];joints=[U,E,W]
        hp=G[:,W,:3,3];sp=G[:,U,:3,3];ep=G[:,E,:3,3];orig=G[:,joints,:3,:3];PP=G[:,C,:3,:3];T0=rest[joints,:3,:3].transpose(0,2,1)
        js=[names.index(s+'_'+dd+str(i)) for dd in DIGITS for i in (1,2,3)]
        held=np.zeros(n,bool)
        for e in specs[k]['windows']:
            if e['side'][0].upper()==s:held[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=True
        rot_lim=np.array([limits(names[j])[0] for j in joints])
        bound=angles(T0@x[:,joints,:3,:3])
        if np.any(bound>rot_lim+.15):
            sh_axis=unit(hp-sp);up=unit(ep-sp);fore=unit(hp-ep)
            knots=np.unique(np.r_[np.arange(0,n,3),n-1]);K=len(knots)
            states=np.array([(a,b,c) for a in [-85,-65,-45,-25,0,25,45,65,85] for b in [-50,-30,-15,0,15,30,50] for c in [-88,-75,-55,-35,-15,0,15,35,55,75,88]])
            if V=='overnight_pronation':states=np.array([(a,b,c) for a in [-24,-12,0,12,24] for b in [-12,-6,0,6,12] for c in [-30,-20,-12,-6,-3,0,3,6,12,20,30]])
            gamma=np.deg2rad(states)
            def rotations(ix,gamma):
                # Rotate shoulder/elbow plane, then twist each segment about its own center line.
                C0,A0,B0=[R.from_rotvec(ax[ix]*ang[:,None]).as_matrix() for ax,ang in zip((sh_axis,up,fore),gamma.T)]
                u=C0@A0@orig[ix,0];e=C0@B0@orig[ix,1]
                return np.stack([PP[ix].transpose(0,2,1)@u,u.transpose(0,2,1)@e,e.transpose(0,2,1)@orig[ix,2]],1)
            costs=[];torso=G[:,spine_index,:3,3] if (spine_index:=names.index('Spine02'))>=0 else None
            fore_orig=np.linalg.norm(ep-torso,axis=1)
            for gam in gamma:
                local=rotations(knots,np.broadcast_to(gam,(K,3)));err=angles(T0@local)
                elbow=R.from_rotvec(sh_axis[knots]*gam[0]).apply(ep[knots]-sp[knots])+sp[knots]
                intrusion=np.maximum(0,np.minimum(.17,fore_orig[knots])-np.linalg.norm(elbow-torso[knots],axis=1))*1000
                costs.append(350*np.maximum(0,err-rot_lim+1.4).sum(1)**2+.06*np.maximum(0,err-rot_lim+12).sum(1)**2+1.1*intrusion**2+.00035*np.sum(np.rad2deg(gam)**2))
            costs=np.stack(costs,1);tree=cKDTree(states);ds,nei=tree.query(states,k=48);prev=costs[0];backs=[]
            for e0 in costs[1:]:
                row=prev[nei]+.21*ds**2;sl=row.argmin(1);ix=nei[np.arange(len(nei)),sl];prev=row[np.arange(len(nei)),sl]+e0;backs.append(ix)
            path=[int(prev.argmin())]
            for ptr in backs[::-1]:path.append(int(ptr[path[-1]]))
            vals=states[path[::-1]];full=np.column_stack([np.interp(fr,knots,col) for col in vals.T]);full=gaussian_filter1d(full,1.15,axis=0)
            dest=rotations(fr,np.deg2rad(full));x[:,joints,:3,:3]=dest;config[s]=dict(knots=knots.tolist(),angles_deg=vals.tolist(),max_joint_before=bound.max(0).tolist(),max_joint_after=angles(T0@dest).max(0).tolist())
        # Correct only free-flight intersecting fingers. Establish the reference from a nearby valid loaded grasp.
        g=fk(x,prior['parents'],z['world_transform']);sk=skins[s]
        for step in range(6):
            bad=np.array([bool(crossings(sk.points(M),sk,M,s)) for M in g]);free=bad&~held
            if not free.any():break
            margin=gaussian_filter1d(maximum_filter1d(free.astype(float),9),2.)
            gain=np.maximum(free.astype(float),margin)*~held
            fingers(x,js,rest[js,:3,:3],gain*(.16 if step<3 else .38));g=fk(x,prior['parents'],z['world_transform'])
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg=dict(parent=base,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),config=config);(d/'config.json').write_text(json.dumps(cfg))
    evaluate(k,V);assess((V,k));print(k,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.branch-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze'] and (HERE/'checks'/r['variant']/(k+'.json')).exists()]
    selected=[k for k in sys.argv[1:] if k in plan]
    if selected:keys=selected
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))

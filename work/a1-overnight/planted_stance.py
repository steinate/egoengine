"""Shift the upright hips separately for each reach, keeping both feet planted and loaded hand surfaces fixed."""
from shared_stance import *
from girdle_reach import protract
from lock import realize,turn
from scipy.ndimage import gaussian_filter1d
import traceback

VERSION='overnight_planted_stance'
TASKS={'organize_the_colorful_cups':'overnight_girdle_trajectory','store_the_toothbrushes_part1':'overnight_event_composite','organize_the_alarm_clocks':'overnight_assumed_mass_search','store_the_toothbrushes_part2':'overnight_girdle_trajectory','organize_the_teaboxes_language':'overnight_yielding_pads','organize_the_glues_language':'overnight_event_composite','pack_in_objects_part1':'overnight_event_composite','sort_the_rubbish_1l2r':'overnight_event_composite','flip_the_package_on_conveyor':'overnight_event_composite','stack_the_boxes_left_right':'overnight_tray_robust'}

def plant_leg(x,g,G,s):
    u,e,w=[names.index(s+'_'+name) for name in ('Thigh','Calf','Foot')]
    oldHip,knee,foot=[g[:,j,:3,3] for j in (u,e,w)];axis=unit(foot-oldHip);goal=G[:,w,:3,3];d=unit(goal-oldHip)
    l=np.linalg.norm(knee-oldHip,axis=1);m=np.linalg.norm(foot-knee,axis=1);reach=np.linalg.norm(goal-oldHip,axis=1);length=np.clip(reach,abs(l-m)+1e-7,l+m-1e-7)
    pole=knee-oldHip-axis*((knee-oldHip)*axis).sum(1,keepdims=True);pole=unit((turn(axis,d)@pole[...,None])[...,0]);h=(l*l+length*length-m*m)/(2*length)
    newknee=oldHip+d*h[:,None]+pole*np.sqrt(np.maximum(0.,l*l-h*h))[:,None];newfoot=oldHip+d*length[:,None]
    a=turn(knee-oldHip,newknee-oldHip)@g[:,u,:3,:3];b=turn(foot-knee,newfoot-newknee)@g[:,e,:3,:3]
    x[:,u,:3,:3]=g[:,prior['parents'][u],:3,:3].transpose(0,2,1)@a;x[:,e,:3,:3]=a.transpose(0,2,1)@b;x[:,w,:3,:3]=b.transpose(0,2,1)@G[:,w,:3,:3]

def solve(k,parent):
    src=worker_path(k,parent)
    if not src.exists() or plan[k]['freeze']:return
    z=dict(np.load(src));wrld=z['world_transform'];x=z['local'].copy();G=fk(x,prior['parents'],wrld);n=len(x);fr=np.arange(n);events=specs[k]['windows']
    moves=[];phases=[];constraints={s:np.zeros(n) for s in 'LR'};notes=[]
    for j,e in enumerate(events):
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper()
        if b-a<5:continue
        ix=np.arange(max(0,a-6),min(n,b+6),max(1,(b-a)//75));wt=ease((fr-a+38)/38)*ease((b+33-fr)/34)
        rec=project(x[ix].copy(),G[ix],wrld if wrld.ndim==2 else wrld[ix],s,True,np.ones(len(ix)),True,steps=140)
        # Initial IK uses each hand's independent clavicle and shoulder limit.
        offset=np.array(rec['stance_translation_m']);moves.append(offset);phases.append(wt);constraints[s]=np.maximum(constraints[s],wt)
        notes.append(dict(event=j,side=s,offset=offset.tolist(),requested=[a,b]))
    if not moves:return
    basis=np.stack(phases);shift=(basis.T@np.array(moves))/np.maximum(1.,basis.sum(0))[:,None];shift=gaussian_filter1d(shift,3,axis=0,mode='nearest')
    # Both foot transforms stay on the original support. Account for leg extension analytically.
    for s in 'LR':
        u,e,w=[names.index(s+'_'+b) for b in ('Thigh','Calf','Foot')];H,K,Ft=[G[:,j,:3,3] for j in (u,e,w)]
        span=np.linalg.norm(K-H,axis=1)+np.linalg.norm(Ft-K,axis=1);horizontal=np.linalg.norm((H+shift-Ft)[:,:2],axis=1);highest=Ft[:,2]+np.sqrt(np.maximum(0,(span-.0001)**2-horizontal**2))
        shift[:,2]=np.minimum(shift[:,2],highest-H[:,2])
    root=np.flatnonzero(prior['parents']<0)[0];M=np.broadcast_to(wrld,(n,4,4));x[:,root,:3,3]+=np.linalg.solve(M[:,:3,:3],shift[...,None])[...,0]
    for s in 'LR':
        g=fk(x,prior['parents'],wrld);plant_leg(x,g,G,s)
    diagnostics={}
    for s in 'LR':
        if not constraints[s].any():continue
        w=names.index(s+'_Hand');goal=G[:,w].copy();goal[:,:3,3]+=shift*(1-constraints[s][:,None]);g=fk(x,prior['parents'],wrld);g=protract(x,g,s,goal,prior['parents'],names,fk,wrld)
        realize(x,g,s,goal);g=fk(x,prior['parents'],wrld);diagnostics[s]=project(x,g,wrld,s,True,polish=True,steps=340)
    actual=fk(x,prior['parents'],wrld);foot={s:float(1000*np.linalg.norm(actual[:,names.index(s+'_Foot'),:3,3]-G[:,names.index(s+'_Foot'),:3,3],axis=1).max()) for s in 'LR'}
    if max(foot.values())>.8:raise ValueError(('foot drift',foot))
    dst=folder/VERSION/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=x));cfg=read(src.with_name('config.json'));cfg.update(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(dst/'worker.npz'),phase_offsets=notes,world_hip_shift_m=shift.tolist(),foot_error_mm=foot,girdles=diagnostics);(dst/'config.json').write_text(json.dumps(cfg))
    evaluate(k,VERSION);assess((VERSION,k));audit_part((k,VERSION));support((k,VERSION));build(k,VERSION);r=summarize(k,VERSION);print('DONE',k,foot,r['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k,parent in TASKS.items():
        try:solve(k,parent)
        except Exception:print(k,traceback.format_exc(),flush=True)

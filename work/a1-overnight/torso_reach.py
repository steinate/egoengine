"""Keep both working hands on their native contact trajectories while allowing small upright thoracic turns."""
from girdle_trajectory import *
from lock import realize,ease
from carry_probe import build
from joint_localization import joint_rows
from support_test import run_one
VERSION='overnight_thoracic_turn'
def fit(k,parent):
    z=dict(np.load(worker_path(k,parent)));x=z['local'];world=z['world_transform'];G=fk(x,prior['parents'],world);n=len(x);fr=np.arange(n);wr={s:names.index(s+'_Hand') for s in 'LR'}
    active={s:np.zeros(n) for s in 'LR'}
    for ev in specs[k]['windows']:
        a=ev.get('start',ev.get('begin'));b=ev.get('end_exclusive',ev.get('end'));side=ev['side'][0].upper()
        active[side]=np.maximum(active[side],ease((fr-a+26)/26)*ease((b+27-fr)/28))
    spine_name=next(nm for nm in ('Spine01','Spine02') if nm in names);j=names.index(spine_name);pj=prior['parents'][j];rest0=prior['rest']
    # Goal is a bending preference derived from the person's lateral shoulder axis and reach demand.
    ratio={}
    for s in 'LR':
        u,e,w=[names.index(s+'_'+part) for part in ('Upperarm','Forearm','Hand')]
        ratio[s]=np.linalg.norm(G[:,w,:3,3]-G[:,u,:3,3],axis=1)/(np.linalg.norm(G[:,e,:3,3]-G[:,u,:3,3],axis=1)+np.linalg.norm(G[:,w,:3,3]-G[:,e,:3,3],axis=1))
    signal=gaussian_filter1d(np.tanh(5*(active['R']*ratio['R']-active['L']*ratio['L'])),6)
    options=[]
    for amp,bias in [(-14,0),(14,0),(-8,0),(8,0),(0,0),(0,-10),(0,10)]:
        ang=np.deg2rad(amp*signal+bias*np.maximum(active['L'],active['R']));Y=x.copy();A=R.from_rotvec(np.c_[np.zeros((n,2)),ang]).as_matrix();Y[:,j,:3,:3]=G[:,pj,:3,:3].transpose(0,2,1)@A@G[:,j,:3,:3]
        gg=fk(Y,prior['parents'],world)
        # Restore global head orientation on the neck after a trunk turn. Both scene cameras stay locked.
        neck=next((i for i,nm in enumerate(names) if nm.lower() in ('neck','neck01')),None)
        if neck is not None:Y[:,neck,:3,:3]=gg[:,prior['parents'][neck],:3,:3].transpose(0,2,1)@G[:,neck,:3,:3]
        seed=Y.copy();diag={};cost=0
        for s in 'LR':
            if active[s].max()==0:continue
            gt=gg[:,wr[s]].copy();ref=G[:,wr[s]];mix=active[s];gt[:,:3,3]+=(ref[:,:3,3]-gt[:,:3,3])*mix[:,None]
            rel=gt[:,:3,:3].transpose(0,2,1)@ref[:,:3,:3];gt[:,:3,:3]=gt[:,:3,:3]@R.from_rotvec(R.from_matrix(rel).as_rotvec()*mix[:,None]).as_matrix()
            scratch=seed.copy();realize(scratch,gg,s,gt);base=fk(scratch,prior['parents'],world)
            diag[s]=project(scratch,base,world,s,True,None,True,steps=180)
            ids=[names.index(s+'_'+l) for l in ['Clavicle','Upperarm','Forearm','Hand']];Y[:,ids]=scratch[:,ids];jerr=np.maximum(0.,np.rad2deg(R.from_matrix((rest0[ids,:3,:3].transpose(0,2,1)@Y[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(n,-1)-[limits(names[i])[0] for i in ids])
            dr=np.linalg.norm(fk(scratch,prior['parents'],world)[:,wr[s],:3,3]-ref[:,:3,3],axis=1)[mix>.999]*1000
            diag[s].update(active_hand_max_mm=float(dr.max()),peak_excess=float(jerr.max()))
            cost+=50*dr.max()+4*max(0,-diag[s]['minimum_forearm_clearance_mm']-6)+12*jerr.max()+2*np.percentile(jerr,97)
        options.append((cost,amp,bias,Y,diag,ang));print(k,amp,bias,round(cost,1),flush=True)
    cost,amp,bias,Y,diag,ang=min(options,key=lambda t:t[0]);dst=folder/VERSION/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=Y))
    cfg=dict(parent=parent,parent_sha=sha(worker_path(k,parent)),worker_sha256=sha(dst/'worker.npz'),solver_sha=sha(__file__),joint=spine_name,thoracic_yaw_deg=np.rad2deg(ang).tolist(),arm_solver_sha=sha(HERE/'girdle_trajectory.py'),arms=diag,feet_fixed=True)
    (dst/'config.json').write_text(json.dumps(cfg));evaluate(k,VERSION);assess((VERSION,k));audit_part((k,VERSION));run_one((k,VERSION));build(k,VERSION);print(k,summarize(k,VERSION)['geometry_reasons'],flush=True)
def safe(job):
    try:fit(*job)
    except Exception:print(job,traceback.format_exc(),flush=True)
if __name__=='__main__':
    for job in [('store_the_toothbrushes_part1','overnight_girdle_trajectory'),('organize_the_colorful_cups','overnight_material_stance'),('store_the_toothbrushes_part2','overnight_unloaded_bounds'),('organize_the_teaboxes_language','overnight_girdle_trajectory'),('sort_the_rubbish_1l2r','overnight_girdle_trajectory')]:safe(job)

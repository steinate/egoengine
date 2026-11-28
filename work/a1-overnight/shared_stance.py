"""Jointly choose one upright stance from both working hands, then solve both shoulder girdles on that same root."""
from girdle_trajectory import *
from scipy.optimize import minimize
from carry_probe import build
V2='overnight_dual_stance'
def solve(k,parent,variant=V2):
    src=worker_path(k,parent)
    if not src.is_file():return
    z=dict(np.load(src));x=z['local'];wrld=z['world_transform'];G=fk(x,prior['parents'],wrld);fr=np.arange(len(x));ws={s:np.zeros(len(x)) for s in 'LR'};root=np.flatnonzero(prior['parents']<0)[0]
    baseline=np.load(specs[k]['input']['worker'])['local'];M=wrld if wrld.ndim==2 else wrld[0];before=M[:3,:3]@(x[0,root,:3,3]-baseline[0,root,:3,3])
    for e in specs[k]['windows']:
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper()
        ws[s]=np.maximum(ws[s],ease((fr-a+24)/24)*ease((b+21-fr)/22))
    ideal={}
    for s in 'LR':
        if ws[s].max()==0:continue
        scratch=x.copy();ideal[s]=np.asarray(project(scratch,G,wrld,s,True,ws[s],True,steps=180)['stance_translation_m'])
    shifts=list(ideal.values());center=np.mean(shifts,axis=0);best=None
    for off in [center,np.zeros(3),*(center*.4+np.asarray(s)*.6 for s in shifts),center+np.array([0,0,-.035])]:
        if np.linalg.norm(before+off)>=.243:continue
        y=x.copy();diag={};merit=0.
        for s in 'LR':
            if s not in ideal:continue
            scratch=x.copy();diag[s]=project(scratch,G,wrld,s,True,ws[s],True,forced_shift=off,steps=210)
            ids=[names.index(s+'_'+name) for name in ('Clavicle','Upperarm','Forearm','Hand')];y[:,ids]=scratch[:,ids];y[:,root]=scratch[:,root]
            angles=np.rad2deg(R.from_matrix((prior['rest'][ids,:3,:3].transpose(0,2,1)@y[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,4)
            excess=float(np.maximum(0.,angles-[limits(names[j])[0] for j in ids]).max());diag[s]['max_joint_excess_deg']=excess
            merit+=15*excess+30*diag[s]['max_wrist_error_mm']+7*max(0,-4-diag[s]['minimum_forearm_clearance_mm'])
        print('shared stance',k,np.round(off,3),round(merit,2),flush=True)
        if best is None or merit<best[0]:best=merit,y,diag,off
        if merit<.08:break
    if best is None:return
    _,y,diag,off=best;out=folder/variant/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y))
    cfg=dict(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),projection_sha=sha(HERE/'girdle_trajectory.py'),root_offset_m=(before+off).tolist(),worker_sha256=sha(out/'worker.npz'),girdles=diag)
    if k.startswith('fold_'):
        from cloth_material import verify_full
        import os,cloth_witness,cloth_relative
        source_cfg=read(src.with_name('config.json'));cfg=dict(source_cfg,**{key:value for key,value in cfg.items()})
        (out/'config.json').write_text(json.dumps(cfg));orig=specs[k]['windows'];specs[k]['windows']=cfg['selected_windows']
        try:
            os.environ['A1_CLOTH_VARIANT']=variant;verify_full(k,specs[k]['windows']);evaluate(k,variant);assess((variant,k));result=summarize(k,variant)
        finally:specs[k]['windows']=orig
        cloth_witness.audit(k);cloth_relative.audit(k)
    else:
        (out/'config.json').write_text(json.dumps(cfg));evaluate(k,variant);assess((variant,k));audit_part((k,variant));support((k,variant));build(k,variant);result=summarize(k,variant)
    print('result',k,result['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k,p in [('store_the_toothbrushes_part1','overnight_girdle_trajectory'),('organize_the_colorful_cups','overnight_material_stance'),('organize_the_alarm_clocks','overnight_load'),('stack_the_boxes_left_right','overnight_block_transfer'),('store_the_toothbrushes_part2','overnight_girdle_trajectory'),('organize_the_teaboxes_language','overnight_yielding_pads')]:
        try:solve(k,p)
        except Exception:print(k,traceback.format_exc(),flush=True)

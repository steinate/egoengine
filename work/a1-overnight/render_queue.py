"""Render eligible improvements in isolated job directories, resuming completed views."""
from qualification import *
from registered_integrity import check_receipt
import subprocess,time,shutil,os
def render(k,v):
    d=HERE/'media'/v/k;d.mkdir(parents=True,exist_ok=True)
    src=worker_path(k,v);sig=sha(src);cams=run/'a1-camera-release/published'/k
    ds=[];info={};cfg=read(src.with_name('config.json'));stage_override=cfg.get('scene_override',{})
    for view in (specs[k]['view'],'front'):
        part=d/view;part.mkdir(exist_ok=True);meta=read(cams/view/'input.json')
        if v=='overnight_registered' and k.startswith('push_'):
            meta=read(run/'a1-drawer-register/config.json')['views'][view].copy();meta.pop('receipt',None)
        if stage_override:
            assert set(stage_override)=={'stage','original'} and Path(stage_override['stage']).parent==Path(stage_override['original'])
            receipt=read(Path(stage_override['original'])/'scene-check.json');assert receipt['frames']==plan[k]['frames'] and check_receipt(receipt)
            meta.update(stage_override)
        meta.update(worker=str(src),worker_sha256=sig)
        if k=='watering_plants_left_arm' and view==specs[k]['view']:meta['ego_mesh']='forearms'
        if k=='open_the_microwave_right_arm_part2' and v!='overnight_registered':
            raise ValueError('use the accepted outward pushing interaction')
        shutil.copyfile(cams/view/'extrinsics.npz',part/'extrinsics.npz')
        (part/'input.json').write_text(json.dumps(meta));info[view]=meta
        rec=part/'render.json'
        scene_stale = bool(stage_override and receipt.get('moving_link') and
                           (not rec.exists() or read(rec).get('scene_motion', {}).get('link') != receipt['moving_link']))
        if scene_stale or not rec.exists() or read(rec)['inputs']!=[sig,sha(part/'extrinsics.npz'),sha(meta['stage']),sha(meta['robot'])] or not (part/'pair.mp4').exists():ds.append(part)
    if ds:
        renderer=[run/'a1-camera-release/render.py']
        if cfg.get('jacket_fit'):renderer.insert(0,HERE/'render_jacket.py')
        with (d/'isaac.log').open('a') as fp:subprocess.run(['bash',run/'run_env41.sh',*renderer,*ds],stdout=fp,stderr=subprocess.STDOUT,check=True)
    hashes=[]
    for view,meta in info.items():
        q=d/view;r=read(q/'render.json');assert r['inputs']==[sig,sha(q/'extrinsics.npz'),sha(meta['stage']),sha(meta['robot'])]
        assert r['frames']==plan[k]['frames'] and r['max_pts_error_s']<.001 and r['max_camera_matrix_error']<1e-7 and sha(q/'pair.mp4')==r['output_sha256']
        hashes.append(r['output_sha256'])
    cfg=read(src.with_name('config.json'));cfg.update(render_views=info,published_variant=v,overnight_audit=summarize(k,v))
    (d/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));shutil.copyfile(src,d/'worker.npz')
    tmp=d/'verification.tmp';tmp.write_text(json.dumps(dict(key=k,variant=v,worker=sig,rendered_video_sha256=hashes)));tmp.replace(d/'verified.json')
def scan():
    import importlib, qualification, parts
    importlib.reload(parts)
    pick=importlib.reload(qualification).choose
    pending=[]
    for k,r in plan.items():
        if r['freeze'] or r['variant'] in ('knob-brake-184--8.0',):continue
        if not (HERE/'scores'/r['variant']/(k+'.json')).exists():continue
        try:
            opt=pick(k)
            if opt==r['variant']:continue
            out=HERE/'media'/opt/k
            if (out/'verified.json').exists() and read(out/'verified.json').get('worker')==sha(worker_path(k,opt)):continue
            error=out/'last-error.txt'
            if error.is_file() and time.time()-error.stat().st_mtime<300:continue
            pending.append((k,opt))
        except Exception:(HERE/(k+'.select-error')).write_text(traceback.format_exc())
    pending.sort(key=lambda item:0 if item[1] in ('overnight_knob_approach','overnight_knob_balanced','overnight_native_bounds','overnight_finger_space') else 1 if item[0].startswith('hang_the_cup') else 2 if item[1] in ('overnight_solid','overnight_trim','overnight_tail','overnight_free_reach','overnight_handle_reach') else 3)
    for k,v in pending:
        if (HERE/'stop-render-queue').exists():break
        try:render(k,v);print('verified',k,v,flush=True)
        except Exception:
            d=HERE/'media'/v/k;d.mkdir(exist_ok=True,parents=True);(d/'last-error.txt').write_text(traceback.format_exc())
    return len(pending)
if __name__=='__main__':
    from night_run import active
    # A previously running coordinator may have exited while its Isaac process finished both views.
    while active('render.py'):time.sleep(5)
    # Prioritize the two measured cup-handle corrections before scanning the full catalog.
    for k in ('push_the_storagefurniture_left_arm_middle','open_the_microwave_right_arm_part2','hang_the_cup_on_rack_left_arm','hang_the_cup_on_rack_right_arm'):
        try:
            v=choose(k)
            if v!=plan[k]['variant'] and not (HERE/'media'/v/k/'verified.json').exists():
                render(k,v);print('verified',k,v,flush=True)
        except Exception:(HERE/(k+'.priority-error')).write_text(traceback.format_exc())
    while True:
        done=scan()
        if (HERE/'stop-render-queue').exists():break
        if not done:
            state=HERE/'status/night.json'
            if state.is_file() and read(state).get('status','').startswith('求解批次结束'):
                (HERE/'status/render-drained.json').write_text(json.dumps(dict(time=time.time(),verified=len(list((HERE/'media').glob('*/*/verified.json'))))))
                break
            time.sleep(35)

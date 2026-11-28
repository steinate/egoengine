"""Select audited clips and render each selection with its original two calibrated views."""
import json,hashlib,shutil,subprocess,os,sys,time
from pathlib import Path
from variants import selection_order
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
run=root.parent
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=load(root/'inventory.json')
def check(k,v):
    gp=root/'gates'/v/(k+'.json');cp=root/v/(k+'.json')
    if not (gp.exists() and cp.exists()):return ['pending']
    g,c=load(gp),load(cp)
    if c['sha256']!=g['sha']:return ['different motions']
    problems=[]
    if any(c['cross'].values()):problems.append('指间相交')
    for e in c['events']:
        if 'geometry_error' in e:problems.append('几何数据未核实');continue
        if e['missing_patch' if e['action']=='push' else 'missing_opposition']:problems.append('指垫接触不足' if e['action']=='push' else '对向抓握不足')
    if any(e['penetration'] for e in g['events']):problems.append('穿过目标表面')
    if any(e['early_motion'] is not None for e in g['events']):problems.append('起动时接触不足')
    if any(g['table'].values()):problems.append('穿过桌面')
    if g['joints']['frames']:problems.append('关节总角超限')
    return list(dict.fromkeys(problems))
def choose(k):
    for v in selection_order(k):
        if not check(k,v):return v
def prepare(k,v):
    out=root/'released'/k;out.mkdir(exist_ok=True,parents=True)
    row=rows[k];src=root/({'after':'candidate'}.get(v,v))/k
    motion=src/'worker.npz';digest=sha(motion);camroot=run/'a1-camera-release/published'/k
    for view in [row['view'],'front']:
        d=out/view;d.mkdir(exist_ok=True);meta=load(camroot/view/'input.json')
        cal=camroot/view/'extrinsics.npz'
        target=d/'extrinsics.npz'
        if not target.exists():shutil.copyfile(cal,target)
        assert sha(cal)==sha(target)
        meta.update(worker=str(motion),worker_sha256=digest)
        if k=='watering_plants_left_arm' and view==row['view']:
            meta['ego_mesh']='forearms'
        (d/'input.json').write_text(json.dumps(meta))
    cfg=load(src/'config.json');cfg.update(published_variant=v,audit=load(root/v/(k+'.json')),geometry_gate=load(root/'gates'/v/(k+'.json')))
    cfg['render_views']={view:load(out/view/'input.json') for view in (row['view'],'front')}
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
    return out
def render(batch):
    commands=[];keys=[]
    for k,v in batch:
        out=prepare(k,v);keys.append(k);commands.extend([out/rows[k]['view'],out/'front'])
    commands=[d for d in commands if not (d/'render.json').exists() or load(d/'render.json')['inputs'][0]!=load(d/'input.json')['worker_sha256'] or load(d/'render.json').get('ego_mesh')!=load(d/'input.json').get('ego_mesh')]
    with (root/('render-'+keys[0]+'.log')).open('a') as log:
        if commands:subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',*commands],stdout=log,stderr=subprocess.STDOUT,check=True)
    for k,v in batch:
        r=root/'released'/k
        for view in (rows[k]['view'],'front'):
            d=r/view;rr=load(d/'render.json');meta=load(d/'input.json')
            assert rr['inputs']==[sha(Path(meta['worker'])),sha(d/'extrinsics.npz'),sha(Path(meta['stage'])),sha(Path(meta['robot']))]
            assert rr['output_sha256']==sha(d/'pair.mp4') and rr['frames']==rows[k]['frames'] and rr['max_pts_error_s']<.001 and rr['max_camera_matrix_error']<1e-7
        (r/'verified.json').write_text(json.dumps(dict(key=k,variant=v,rendered_video_sha256=[load(r/view/'render.json')['output_sha256'] for view in (rows[k]['view'],'front')])))
    print('rendered',keys,flush=True)
if __name__=='__main__':
    keys=[(k,v) for k in rows if not k.startswith('pour_') and (v:=choose(k)) and v!='before' and not (root/'released'/k/'verified.json').exists()]
    print('queue',keys,flush=True)
    for item in keys:
        for attempt in range(2):
            try:
                render([item])
                break
            except (subprocess.SubprocessError,AssertionError,OSError) as exc:
                print(item,attempt,str(exc),flush=True)


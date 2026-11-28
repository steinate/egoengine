"""Render only the currently selected motion in each camera, with a bounded GPU queue."""
import hashlib,json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(root/'index.json')
def active():
    out=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:a=(p/'cmdline').read_bytes().decode().split('\0')
        except (FileNotFoundError,PermissionError,UnicodeDecodeError,ProcessLookupError):continue
        if len(a)>1 and '/kit/python/bin/python' in a[0] and any(str(root) in it for it in a[1:]):out.append(a)
    return out
def scan():
    result=[]
    for r in rows:
        k=r['key'];base=next(d/k for d in [root/'cloth-pinch-release',root/'sandwich',root/'posture',root/'release',root/'final'] if (d/k/'analysis.json').is_file());expected=read(base/'analysis.json')['worker_sha256'];liquid=k.startswith(('pour_','watering_'))
        fluid=root/k/'liquid' if liquid else None
        if k.startswith('pour_water') and (root/k/'liquid-native/surface.json').exists() and read(root/k/'liquid-native/surface.json')['inner_box_occupancy']['cup']['end']>0:fluid=root/k/'liquid-native'
        keys=[(base/v,v) for v in [r['recorded_view'],'front']]
        eye=root/'eye-review'/k/'eyes'
        if (eye/'input.json').is_file():keys.append((eye,'eyes'))
        for place,v in keys:
            if v=='eyes':
                cfg=read(place/'input.json')
                if cfg['worker_sha256']!=expected:continue
            else:
                if sha(place/'extrinsics.npz')!=r['inputs'][v][1]:raise ValueError(f'{k}/{v}: calibration differs from the archived episode')
                cfg=read(place/'source.json');cfg.update(worker=str(base/'worker.npz'),worker_sha256=expected)
                cfg.pop('worker_guard',None);cfg.pop('front_surface',None)
                if k in ('fold_short_shirts','fold_short_pants') and not cfg.get('full_body'):cfg.setdefault('ego_mesh','left_sleeve')
                if not (place/'input.json').exists() or read(place/'input.json')!=cfg:(place/'input.json').write_text(json.dumps(cfg))
            receipt=place/'render.json';surface=None if fluid is None else read(fluid/'surface.json')['geometry_sha256']
            ok=False
            if receipt.exists() and (place/'pair.mp4').exists():
                rec=read(receipt)
                sig=[expected,sha(place/'extrinsics.npz'),*r['inputs'][r['recorded_view']][2:]]
                ok=rec['inputs']==sig and rec['frames']==r['frames'] and rec['max_pts_error_s']<.001 and rec['max_camera_matrix_error']<1e-6 and rec.get('fluid_surface_sha256')==surface
            if not ok:result.append((place,fluid,r['frames']))
    return result
if __name__=='__main__':
    log=root/'queue-logs';log.mkdir(exist_ok=True);live={};attempts={};idx=0;last=None
    while True:
        for proc,(dirs,fp) in list(live.items()):
            if proc.poll() is not None:
                fp.close();del live[proc]
        current=scan();ps=active();external={str(a) for group in ps for a in group if a.startswith(str(root)+'/')};busy={str(p) for ds,_ in live.values() for p in ds}|external
        jobs=[item for item in current if str(item[0]) not in busy and attempts.get(item[0],0)<3]
        if len(current)!=last:print('remaining',len(current),'active',len(ps),flush=True);last=len(current)
        if not current and not live:break
        if not jobs and not live and not ps and current:raise RuntimeError('unrendered views '+str([str(t[0]) for t in current]))
        mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().splitlines()[0])
        if jobs and max(len(live),len(ps))<3 and mem<31500:
            todo=[];fluid=jobs[0][1]
            for path,fl,n in jobs:
                if fl==fluid:todo.append(path)
                if len(todo)==5:break
            env=os.environ.copy()
            if fluid:env['A1_BAKED_SURFACE']=str(fluid)
            render=root/'fluid_renderer.py' if fluid else root.parent/'a1-camera-release/render.py'
            out=(log/('pass-'+str(os.getpid())+'-'+str(idx)+'.log')).open('w');idx+=1
            proc=subprocess.Popen(['bash',str(root.parent/'run_env41.sh'),str(render),*map(str,todo)],stdout=out,stderr=subprocess.STDOUT,env=env)
            for p in todo:attempts[p]=attempts.get(p,0)+1
            live[proc]=todo,out
            print('launch',idx,*[str(p.relative_to(root)) for p in todo],flush=True);time.sleep(6)
        else:time.sleep(8)

"""Single-file review edition. All media and manual decisions are tied to the candidate motion hash."""
from pathlib import Path
import hashlib,json,zipfile,io,base64,os,tempfile,mmap,re,sys
from prepare import A,D
here=Path(__file__).resolve().parent
OUT=D/'InternData-A1-90项关节限位-独立复核.html'
def js(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').encode()
def read(p):return json.loads(p.read_bytes())
def bundle(k,row,report,media,eye_media=None):
    p=A/k;out=io.BytesIO()
    cameras = (row['recorded_view'], 'front')
    skin = here.parent/'a1-idle-review/worker_skin.py'
    view_inputs = {v: read(A/'review'/k/v/'render.json')['inputs'] for v in cameras}
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(p/'worker.npz','worker.npz');z.writestr('config.json',js(dict(report,worker_skin_sha256=hashlib.sha256(skin.read_bytes()).hexdigest(),scene_renderer_sha256=hashlib.sha256((A/'camera_renderer.py').read_bytes()).hexdigest(),episode=row['episode'],task=k,views=view_inputs,frame_rate=30,video=media,worker_eye_video=eye_media,source_archive='InternData-A1-逐任务IK/'+k+'.zip')))
        z.write(p/'bilateral.json','bilateral.json')
        for n in ('native.json','view-audit.json','task.json'):z.write(p/n,n)
        if report.get('slice_opposition'):
            for file in sorted((p/'slice-pinch').rglob('*')):
                if file.is_file():z.write(file, str(file.relative_to(p)))
            for module in ('sandwich_pinch.py','sandwich_smooth.py','sandwich_search.py','sandwich_approach.py','sandwich_verify.py','sandwich_load_search.py','sandwich_physics.py','sandwich_full_search.py','sandwich_carry.py','spider_feedback.py'):
                z.write(here/module,'methods/'+module)
            z.write(here.parent/'a1-conveyor-grip/geometry.py','methods/geometry.py')
            for module in ('pad_probe.py','wrench.py','passive.py'):z.write(here.parent/'a1-slice-pinch'/module,'methods/slice/'+module)
        if report.get('cube_grip'):
            for file in sorted((p/'cube-contact').rglob('*')):
                if file.is_file():z.write(file,str(file.relative_to(p)))
            for file in sorted(here.glob('cube_*.py')):z.write(file,'methods/'+file.name)
            for module in ('spider_feedback.py','kettle_wrap.py','kettle_motion.py','free_load.py'):
                z.write(here/module,'methods/'+module)
            z.write(here.parent/'a1-basic-review/quality/dynamic_passive.py','methods/dynamic_passive.py')
            z.writestr('cube-contact/README.txt','解压后可用 python methods/cube_verify_replay.py 独立复跑两个方块从桌面起抓至释放前的自由承重测试。依赖 mujoco==3.3.1、numpy、scipy。load-L.npz 和 load-R.npz 保存原方块几何、质量、桌高和 Worker 各手部连杆的驱动。recipe.json 记录本 episode 的求解选项，worker.npz 保存逐帧骨架。')
        if report.get('cloth_pinch'):
            for file in sorted((p/'cloth-pinch').iterdir()):
                if file.is_file():z.write(file,'cloth-pinch/'+file.name)
            for file in sorted(here.glob('cloth_*.py')):z.write(file,'methods/'+file.name)
            for module in ('spider_feedback.py','camera_source_check.py','camera_source_export.py'):
                z.write(here/module,'methods/'+module)
        if report.get('kettle_wrap'):
            for file in sorted((p/'handle-grip').iterdir()):
                if file.is_file():z.write(file,'handle-grip/'+file.name)
            for module in ('kettle_wrap.py','kettle_tensor.py','kettle_tensor_input.py','kettle_motion.py','kettle_select.py','kettle_clearance.py','kettle_stance.py','kettle_release.py'):
                z.write(here/module,'methods/'+module)
        if (p/'recorded-dark.json').is_file():z.write(p/'recorded-dark.json','recorded-dark.json')
        if (p/'eyes/camera.json').exists() and (A/'review'/k/'eyes/render.json').is_file() and read(A/'review'/k/'eyes/render.json')['inputs'][0]==report['worker_sha256']:
            z.write(A/'review'/k/'eyes/render.json','optional-eyes/render.json')
            for n in ('input.json','extrinsics.npz','camera.json'):z.write(p/'eyes'/n,'optional-eyes/'+n)
        z.writestr('README.txt','使用本项已求解的 Worker 骨架和归档的两套相机重放。安装所需的 Isaac Sim 4.1 环境并挂载原场景、模型和机械臂视频。运行 python3 replay.py --run /path/to/run --output /path/to/new-output，可追加 --map-root OLD=NEW。液体任务使用 liquid.json 中记录并校验的动态表面缓存。')
        z.write(skin,'worker_skin.py')
        z.write(here/'replay.py','replay.py');z.write(A/'camera_renderer.py','camera_renderer.py')
        for v in (row['recorded_view'],'front'):
            z.write(p/v/'extrinsics.npz',v+'/extrinsics.npz')
            base=A/'review'/k/v
            for fn in ['input.json','render.json']:z.write(base/fn,v+'/'+fn)
        if (p/'free-load.json').is_file() and read(p/'free-load.json')['worker_sha256']==report['worker_sha256']:z.write(p/'free-load.json','free-load.json')
        if (p/'liquid.json').is_file():z.write(p/'liquid.json','liquid.json')
        # Bundle the exact recorded scene whenever the original reproduction archive contained it.
        with zipfile.ZipFile(D/'InternData-A1-逐任务IK'/(k+'.zip')) as original:
            z.writestr('source-ik/config.json', original.read('config.json'))
            for n in ('replay.usda','scene-check.json','registration.npz','registration.json'):
                if n in original.namelist():z.writestr(n,original.read(n))
        for n in ('solve.py','contact.py','refine.py','finalize.py','girdle.py','digits.cc','bilateral.py','liquid.py','mesh_liquid.py','fluid_render_support.py','fluid_renderer.py','render_batch.py','sequence_contact.py','material_grasp.py','pad_fit.py','torso_fit.py','view_audit.py','native_audit.py'):
            z.write(here/n,'methods/'+n)
    return out.getvalue()
def main(only=None,camera_only=False):
    from camera_source_check import audit
    audit()
    only={only} if isinstance(only,str) else set(only or [])
    previous={}
    if only or camera_only:
        with OUT.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as page:
            data=re.search(rb'<script type="application/json" id="data">([^<]+)</script>',page)
            previous={r['k']:r for r in json.loads(data[1])}
            if only-previous.keys():raise ValueError(only-previous.keys())
    approval_file=A/'affordance-review/human-approval.json'
    approvals=read(approval_file) if approval_file.exists() else {}
    index=read(A/'index.json');tracks=read(A.parent/'a1-scene-motion/scene_tracks.json');rows=[];clips={}
    for r in index:
        k=r['key']
        if camera_only or (only and k not in only):
            rows.append(previous[k]);continue
        d=read(A/k/'analysis.json');two=read(A/k/'bilateral.json');assert two['worker_sha256']==d['worker_sha256'];q=d['after'];vis=[]
        for e in d['contacts']:
            if 'contact_fraction' not in e:vis.append(dict(text='缺少目标表面',f=e['start']));continue
            if e['contact_fraction']<.9:vis.append(dict(text=f"{'左' if e['side']=='L' else '右'}手 · 指垫接近表面 {100*e['contact_fraction']:.0f}%",f=e['worst_frame']))
            if e.get('hand_depth_max_mm',0)>4:vis.append(dict(text=f"手部网格压入 {e['hand_depth_max_mm']:.1f} mm",f=e['depth_worst_frame']))
        mf=A/'review/videos'/(k+'.json');video=A/'review/videos'/(k+'.mp4');ready=video.is_file() and mf.is_file()
        if ready:
            rec=read(mf);src=[read(A/'review'/k/v/'render.json') for v in (r['recorded_view'],'front')]
            ready=all(t['inputs'][0]==d['worker_sha256'] for t in src) and [t['output_sha256'] for t in src]==rec['sources'][1:] and hashlib.sha256(video.read_bytes()).hexdigest()==rec['sha256']
        evideo=video.with_name(k+'-eyes.mp4');emeta=evideo.with_suffix('.json');eye_ready=False
        if ready and emeta.exists() and evideo.exists():
            er=read(A/'review'/k/'eyes/render.json');er0=read(emeta)
            eye_ready=er['inputs'][0]==d['worker_sha256'] and er0['sources'][1:]==[er['output_sha256'],src[1]['output_sha256']] and er0['sha256']==hashlib.sha256(evideo.read_bytes()).hexdigest()
        if ready:clips[k]=(video,bundle(k,r,d,rec,er0 if eye_ready else None),evideo if eye_ready else None)
        audit=read(A/k/'view-audit.json');native=read(A/k/'native.json');assert audit['worker_sha256']==native['worker_sha256']==d['worker_sha256']
        camera=read(A/k/r['recorded_view']/'source.json');camtype='数据集头部机位'
        if camera.get('full_body'):camtype='数据集外置机位'
        elif 'top camera' in camera['convention']:camtype='数据集俯视机位'
        elif 'Garment' in camera['convention']:camtype='布料数据集机位'
        fluid=k.startswith(('pour_','watering_'));surface=read(A/k/'liquid.json') if (A/k/'liquid.json').exists() else None
        slice_report=read(A/k/'slice-pinch/review.json') if d.get('slice_opposition') else None
        name=r['name'].removesuffix(' · 已人工验证通过') if slice_report or d.get('kettle_wrap') or d.get('cloth_pinch') or d.get('cube_grip') else r['name']
        rows.append(dict(k=k,name=name,cube=d.get('cube_grip'),cloth=d.get('cloth_pinch'),kettle=d.get('kettle_wrap'),slice_report=slice_report,cat=r['cat'],f=r['frames'],ep=r['episode'],loads=(read(A/k/'free-load.json')['events'] if (A/k/'free-load.json').is_file() and read(A/k/'free-load.json')['worker_sha256']==d['worker_sha256'] else []),camtype=camtype,view=r['recorded_view'],checks=audit,recorded_dark=(read(A/k/'recorded-dark.json') if (A/k/'recorded-dark.json').exists() else None),supplement=eye_ready,thumb=native['sides'],available=ready,sha=d['worker_sha256'],issues=vis,
            old={s:d['before'][s]['bad'] for s in 'LR'},joint={s:q[s]['joints'] for s in 'LR'},contacts=d['contacts'],
            speed={s:q[s].get('wrist_speed_peak_mm_frame') for s in 'LR'},acc={s:q[s].get('wrist_accel_peak_mm_frame2') for s in 'LR'},
            digit_cross=sum(q[s]['cross'] for s in 'LR'),between=len(two['frames']),dynamic=tracks[k],fluid=fluid,liquid=surface))
    for row in rows:
        receipt=approvals.get(row['k'],{})
        row['human_verified_sha']=receipt.get('worker_sha256') if receipt.get('worker_sha256')==row['sha'] else None
    tmp=OUT.with_name('.'+OUT.name+'.new')
    with tmp.open('wb') as f:
        f.write((here/'review.html').read_bytes().replace(b'__ROWS__',js(rows)))
        if only or camera_only:
            if only-clips.keys():raise RuntimeError(str(only-clips.keys()))
            with OUT.open('rb') as old,mmap.mmap(old.fileno(),0,access=mmap.ACCESS_READ) as page:
                for tag in re.finditer(rb'<script type="application/octet-stream" id="(?:v|cfg|eye)-([a-zA-Z0-9_]+)">[^<]+</script>',page):
                    if tag[1].decode() not in only:
                        f.write(memoryview(page)[tag.start():tag.end()]);f.write(b'\n')
        for k,(video,config,eyes) in clips.items():
            for kind,content in [('v',video.read_bytes()),('cfg',config)]+([('eye',eyes.read_bytes())] if eyes else []):
                f.write(f'<script type="application/octet-stream" id="{kind}-{k}">'.encode());f.write(base64.b64encode(content));f.write(b'</script>\n')
        f.write(b'</body></html>')
    from release_check import verify
    verify(tmp)
    os.replace(tmp,OUT);print('published',sum(r['available'] for r in rows),'tasks',OUT,flush=True)
if __name__=='__main__':main([] if '--cameras-only' in sys.argv else sys.argv[1:],camera_only='--cameras-only' in sys.argv)

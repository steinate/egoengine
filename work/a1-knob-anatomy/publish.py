"""Publish only the two independently tested motions while retaining recorded cameras, stages and timelines."""
import fcntl,hashlib,importlib.util,json,mmap,os,tempfile,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('scene_publisher',here.parent/'a1-scene-motion/publish.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=m.art/'a1-knob-anatomy/release'
sha=m.gallery.sha
sources=['https://pubmed.ncbi.nlm.nih.gov/1861019/','https://pubmed.ncbi.nlm.nih.gov/29472046/','https://doi.org/10.2106/00004623-198163060-00002']
def get(p):return json.loads(p.read_bytes())
def archive(k,c,validation,receipt):
    path=m.downloads/'InternData-A1-逐任务IK'/(k+'.zip')
    p=base/k
    with zipfile.ZipFile(path) as z:entries={n:z.read(n) for n in z.namelist()}
    old=json.loads(entries['config.json'])
    assert old['worker_sha256'] in (c['source_sha256'],c['worker_sha256'])
    keep={name:old[name] for name in ('scene_override','scene_renderer_sha256','render_views','episode') if name in old}
    entries.update({'config.json':m.js(dict(c,**keep,published_variant='knob_anatomical_grip',references=sources)),
        'worker.npz':(p/'worker.npz').read_bytes(),'validation.json':m.js(validation),'frame-audit.json':(p/'frame-audit.json').read_bytes(),
        'passive.json':(p/'passive.json').read_bytes(),'video.json':m.js(receipt)})
    for v in ('tasks','front'):
        for f in ('input.json','render.json'):entries[v+'/'+f]=(p/v/f).read_bytes()
        assert hashlib.sha256(entries[v+'/extrinsics.npz']).hexdigest()==get(p/v/'render.json')['inputs'][1]
    for f in ('fit.py','free_fingers.py','seat.py','shoulder.py','model_inputs.py','passive.py','frame_audit.py','render.py'):
        entries['solver/'+f]=(here/f).read_bytes()
    entries['solver/knob_rollout.cc']=(here.parent/'a1-overnight/knob_rollout.cc').read_bytes()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:tmp=Path(fp.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for n,b in entries.items():z.writestr(n,b)
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None and hashlib.sha256(z.read('worker.npz')).hexdigest()==c['worker_sha256']
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def main():
    m.composer.CACHE=base;(base/'videos').mkdir(exist_ok=True)
    paired={};triples={};claims={}
    def update(row,share):
        k=row['key'];p=base/k
        if not (p/'config.json').is_file():return
        if share:
            review,note=claims[k];row.update(currentReview=review,graspReview=note,reasons=[]);return
        c=get(p/'config.json');g=get(p/'frame-audit.json');phys=get(p/'passive.json');d=c['diagnostics']['after'];q=phys['trials']['1000-0.65-hand1']
        assert c['worker_sha256']==sha(p/'worker.npz')==phys['worker']==g['worker_sha256']
        assert q['passed'] and phys['trials']['1000-0.45-hand1']['passed'] and not g['cross_frames']
        assert g['thumb_index_contact_frames']==g['holding_frames'] and g['max_depth_mm']<=2.5
        cv=row['config'];assert cv['motion']['sha256'] in (c['source_sha256'],c['worker_sha256'])
        visual=f"全程 {row['frames']} 帧检查未发现异指网格交叉；持握 {g['holding_frames']} 帧，拇指与食指指腹均接近凸棱。腕侧偏峰值 {max(map(abs,d['wrist_dev'])):.1f}°，肘部最大横向单帧位移 {d['elbow_lateral_peak_step_mm']:.1f} mm。"
        test=f"关闭角度驱动的 55 g 被动旋钮模型，摩擦系数 0.65 时转过 {q['final_deg']:.1f}°，参照 {phys['reference_deg']:.1f}°，角度 RMSE {q['rmse_deg']:.1f}°。蒙皮相对旋钮最大压入 {g['max_depth_mm']:.1f} mm。"
        review=dict(status='新版双视角已更新',visual=visual,physics=test,reasons=[],motion=c['worker_sha256']);note=visual+test;claims[k]=review,note
        cv['motion']['sha256']=c['worker_sha256']
        validation=dict(worker=c['worker_sha256'],before=c['diagnostics']['before'],after=d,geometry={k:v for k,v in g.items() if k!='frames'},physics=phys,review=review)
        cv.update(ik=dict(c,published_variant='knob_anatomical_grip',references=sources),validation=validation,selected_method='Worker 原生骨架双骨段 IK、跨帧肘部连续性、指腹接触和被动铰链复验')
        for field in ('overnight','recorded_contact_visibility','solver_evidence','fitted_parameters','checkpoints','matched_motion_path','ik_reconstruction','front_character_inputs','idle_arm_solution','solver'):cv.pop(field,None)
        cv['replay_command']='python replay.py --run /path/to/run --output /path/to/replay'
        row.update(currentReview=review,conveyor_note=note,qa=dict(reasons=[],framing={},site=True,note=note,worker=c['worker_sha256']))
        inputs={}
        for v,suf in [('tasks',''),('front','-front')]:
            r=get(p/v/'render.json');cm=cv['views'][v]
            assert r['inputs']==[c['worker_sha256'],cm['camera_sha256'],cm['stage_sha256'],cm['robot_sha256']]
            assert r['frames']==r['scene_motion']['verified_frames']==row['frames'] and r['scene_motion']['max_world_matrix_error']<1.e-6 and r['max_pts_error_s']<.001
            assert r['output_sha256']==sha(p/v/'pair.mp4');cm.update(input=get(p/v/'input.json'),frames=row['frames'],video_sha256=r['output_sha256'],scene_motion=r['scene_motion'])
            paired[k+suf]=inputs[k+suf]=p/v/'pair.mp4'
        report=m.composer.compose(row,inputs);triples[k]=base/'videos'/(k+'.mp4')
        archive(k,c,validation,report)
    with (m.runs/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        m.media_page(m.page,False,update,paired);m.media_page(m.share,True,update,triples)
        m.gallery.compress(m.share.with_suffix('.zip'),[(m.share,m.share.name)])
        print('published',sorted(claims))
if __name__=='__main__':main()

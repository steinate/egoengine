"""Replace both clips and their recipe in the original, standalone task browser."""
from pathlib import Path
import base64, hashlib, json, mmap, os, tempfile
from release import tag, base, sha
key='open_the_microwave_right_arm_part2'
dest=Path.home()/'Downloads/InternData-A1-A基础操作-机械臂与人手对照.html'
def publish():
    motion=base/'released'/key
    cfg=json.loads((motion/'config.json').read_text())
    receipt=cfg['directional_test']
    assert receipt['worker_sha256']==sha(motion/'worker.npz')==cfg['worker_sha256']
    note='无把手门已留缝。右手从自由端接近，食指和中指抵住内侧后向外推。末段袖口遮住部分指尖。'
    patch={}
    with dest.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        interval=tag(m,'data');rows=json.loads(m[slice(*interval)])
        row=next(v for v in rows if v['key']==key)
        original=row['config'];views=original['views']
        for view,suffix in [(row['recorded_view'],''),('front','-front')]:
            r=json.loads((motion/view/'render.json').read_text())
            assert r['inputs'][1:]==[views[view][x] for x in ('camera_sha256','stage_sha256','robot_sha256')]
            blob=(motion/view/'pair.mp4').read_bytes();assert hashlib.sha256(blob).hexdigest()==r['output_sha256']
            patch[tag(m,'media-'+key+suffix)]=base64.b64encode(blob)
            views[view].update(input=cfg['render_views'][view],video_sha256=r['output_sha256'])
        row['config']={k:original[k] for k in ('key','rig','simulator','episode','source_frames','scene_inputs','assets','original_run','default_view','views','official_camera_verification','source_scene','source_recording','layout','interaction_windows')}
        row['config'].update(ik=cfg,motion={'file':'worker.npz','sha256':cfg['worker_sha256'],'archive_path':f'poses/published/{key}/worker.npz'})
        row['qa'].update(worker=cfg['worker_sha256'],note=note)
        row['pushNote']=note+' 交互段 189 帧，两指指腹均在门内侧 3.5 毫米内。'
        row['grip']='门内侧自由端'
        patch[interval]=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()
        anchor=b'function reviewNote(m,angle){';assert m.find(anchor)>=0;idx=m.find(anchor)+len(anchor)
        if b'if(m.pushNote)return m.pushNote;' not in m[idx:idx+100]:patch[idx,idx]=b'if(m.pushNote)return m.pushNote;'
        anchor=b';for(const b of q(\'#tasks\').children)';assert m.find(anchor)>=0;idx=m.find(anchor)
        if b'if(m.pushNote)q(' not in m[max(0,idx-450):idx]:patch[idx,idx]=b";if(m.pushNote)q('#details').textContent=[m.key,m.episode,m.frames+' f / 30 fps'].join('  |  ')"
        with tempfile.NamedTemporaryFile(dir=dest.parent,prefix='.door-',delete=False) as out:
            last=0
            for (i,j),v in sorted(patch.items()):out.write(m[last:i]);out.write(v);last=j
            out.write(m[last:]);tmp=Path(out.name)
    with tmp.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        for view,suffix in [(row['recorded_view'],''),('front','-front')]:
            assert hashlib.sha256(base64.b64decode(m[slice(*tag(m,'media-'+key+suffix))],validate=True)).hexdigest()==sha(motion/view/'pair.mp4')
    tmp.chmod(dest.stat().st_mode & 0o777);os.replace(tmp,dest)
if __name__=='__main__':publish()

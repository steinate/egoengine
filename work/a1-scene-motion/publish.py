"""Publish checked scene-motion videos and expose fluid omissions alongside the affected examples."""
import base64
import fcntl
import hashlib
import importlib.util
import json
import mmap
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
downloads = Path.home()/'Downloads'
art = Path.home()/'Documents/Codex/artifacts'
audit = art/'a1-scene-motion'
runs = art/'a1-overnight'
page = downloads/'InternData-A1-A基础操作-机械臂与人手对照.html'
share = downloads/'InternData-A1-90项操作对照-分享版.html'


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


gallery = module('gallery_patch', here.parent/'a1-drawer-register/publish.py')
composer = module('triplet', here.parent/'a1-three-view-review/compose.py')
composer.CACHE = audit
(audit/'videos').mkdir(exist_ok=True)


def js(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()


def read(p):
    return json.loads(p.read_bytes())


def media_page(path, share_mode, update, media):
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        i,j = gallery.tag(buf,'data')
        rows=json.loads(buf[i:j])
        for row in rows: update(row,share_mode)
        edits={(i,j):js(rows)}
        for key,p in media.items():
            edits[gallery.tag(buf,'media-'+key)] = base64.b64encode(p.read_bytes())
        if share_mode:
            a=b"$('timeline').max = x.frames-1;"
            b=b"if(x.sceneReplayNote)$('notice').textContent=x.sceneReplayNote+' | '+$('notice').textContent;"+a
        else:
            a=b"q('#reviewnote').textContent=message;q('#reviewnote').hidden=!message;"
            b=b"const sceneMessage=[m.sceneReplayNote,message].filter(Boolean).join(' | ');q('#reviewnote').textContent=sceneMessage;q('#reviewnote').hidden=!sceneMessage;"
        if buf.find(b)<0:
            idx=buf.find(a);assert idx>=0 and buf.find(a,idx+1)<0
            edits[(idx,idx+len(a))]=b
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f2:
            tmp=Path(f2.name);pos=0
            for (a,b),val in sorted(edits.items()):
                f2.write(buf[pos:a]);f2.write(val);pos=b
            f2.write(buf[pos:])
    try:
        with tmp.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
            for key,p in media.items():
                s,e=gallery.tag(buf,'media-'+key)
                assert hashlib.sha256(base64.b64decode(buf[s:e],validate=True)).hexdigest()==gallery.sha(p)
        tmp.chmod(path.stat().st_mode & 0o777);os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def archive(key, receipt, views):
    path=downloads/'InternData-A1-逐任务IK'/(key+'.zip')
    renderer=(here.parent/'a1-idle-review/render.py').read_bytes()
    with zipfile.ZipFile(path) as original:
        entries={n:original.read(n) for n in original.namelist()}
    cfg=json.loads(entries['config.json'])
    assert cfg['worker_sha256']==receipt['motion']
    for v,record in views.items():
        old=json.loads(entries[v+'/render.json'])
        assert record['inputs']==old['inputs']
        entries[v+'/render.json']=js(record)
    entries['video.json']=js(receipt)
    cfg['scene_renderer_sha256']=hashlib.sha256(renderer).hexdigest()
    entries['config.json']=js(cfg)
    entries['camera_renderer.py']=renderer
    entries['replay.py']=(here.parent/'a1-overnight/replay.py').read_bytes()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:tmp=Path(f.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for name,content in entries.items():z.writestr(name,content)
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def main():
    tracks=read(audit/'scene_tracks.json')
    fluids=read(audit/'fluid_inventory.json')
    releases=read(runs/'published.json')
    paired={};triples={}
    def update(row,share_mode):
        k=row['key']
        if k in fluids:
            note='该 episode 的原始记录保存了容器位姿，未找到逐帧液体粒子。Worker 回放缺少液体效果。'
            if k.startswith('pour_water'):
                t=next(x for x in tracks[k]['animated'] if '/pot/' in x['path'])
                note=f"壶体最大位移 {100*t['local_translation_span']:.1f} 厘米，最大转角 {t['rotation_deg']:.1f}°。"+note
            row['sceneReplayNote']=note
        if not tracks[k].get('old_renderer_issues'):return
        assert k.startswith('rotate_')
        span=tracks[k]['animated'][0]['rotation_deg']
        row['sceneReplayNote']=f"旋钮回放已修复。两机位全部 {row['frames']} 帧已核对活动部件，重建轨迹最大转角 {span:.1f}°。"
        if share_mode:return
        cfg=row['config'];view=row['recorded_view']
        recs={}; files={}
        for v,suffix in [(view,''),('front','-front')]:
            p=audit/k/v
            r=read(p/'render.json');rec=cfg['views'][v]
            assert r['inputs']==[cfg['motion']['sha256'],rec['camera_sha256'],rec['stage_sha256'],rec['robot_sha256']]
            check=r['scene_motion']
            assert check['verified_frames']==row['frames'] and check['max_world_matrix_error']<1e-6 and r['max_pts_error_s']<.001
            assert r['output_sha256']==gallery.sha(p/'pair.mp4')
            rec.update(video_sha256=r['output_sha256'],scene_motion=check)
            recs[v]=r;paired[k+suffix]=files[k+suffix]=p/'pair.mp4'
        meta=json.loads(json.dumps(row))
        for v in (view,'front'): meta['config']['views'][v]['frames']=row['frames']
        trip=composer.compose(meta,files)
        triples[k]=audit/'videos'/(k+'.mp4')
        receipt=dict(key=k,sha=trip['sha256'],frames=row['frames'],motion=cfg['motion']['sha256'],source_videos=trip['sources'][1:])
        archive(k,receipt,recs)
        (audit/k/'video.json').write_bytes(js(receipt))
        cache=runs/'media'/releases[k]['variant']/k
        for v in recs:
            for name in ('pair.mp4','render.json'):shutil.copyfile(audit/k/v/name,cache/v/name)
        verified=read(cache/'verified.json');verified['rendered_video_sha256']=receipt['source_videos']
        (cache/'verified.json').write_bytes(js(verified))
        shutil.copyfile(audit/k/'video.json',cache/'video.json');shutil.copyfile(triples[k],cache/'triplet.mp4')
        releases[k]['triplet']=receipt['sha']
    with (runs/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        media_page(page,False,update,paired)
        media_page(share,True,update,triples)
        gallery.compress(share.with_suffix('.zip'),[(share,share.name)])
        tmp=runs/'published.motion.tmp';tmp.write_bytes(js(releases));os.replace(tmp,runs/'published.json')


if __name__=='__main__':main()

"""Install two checked recordings into the existing self-contained review document."""
import base64, hashlib, json, os, re, shutil
from pathlib import Path
import numpy as np
from geometry import *
from transport import sha
R=Path.home()/'Documents/Codex/artifacts'
C=R/'a1-conveyor-grip'
D=Path.home()/'Downloads'
DEST=D/'InternData-A1-传送带抓取'
PAGE=D/'InternData-A1-A基础操作-机械臂与人手对照.html'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def main(keys):
    page=PAGE.read_bytes();prefix=b'<script type="application/json" id="data">';i=page.index(prefix)+len(prefix);end=page.index(b'</script>',i);items=json.loads(page[i:end]);assert len(items)==90
    media={};folder=Path(__file__).parent;DEST.mkdir(exist_ok=True)
    for key in keys:
        item=next(r for r in items if r['key']==key);dr=C/('aligned' if key=='pick_the_package_on_conveyor' else 'final')/key;rec=read(dr/'config.json');metrics=read(dr/'metrics.json')
        orig=read(R/'a1-camera-release/release/final'/key/'config.json')
        assert rec['source_worker_sha256']==orig['motion']['sha256'] and rec['worker_sha256']==sha(dr/'worker.npz')
        o=DEST/key;o.mkdir(exist_ok=True)
        cfg={k:orig[k] for k in ('key','rig','simulator','episode','source_frames','source_recording','source_scene','layout','category','interaction_windows','scene_inputs','assets','original_run','default_view','official_camera_verification')}
        cfg.update(schema=3,motion={'file':'worker.npz','sha256':rec['worker_sha256'],'source_sha256':rec['source_worker_sha256']},ik=rec,hold_measurements=metrics,views={},measurement_scope='原始物体轨迹回放。距离场与原生手部蒙皮逐帧计算。掌面近接面积按距表面 2 mm 以内的网格顶点面积加权。未关闭物体驱动测试。')
        shutil.copy2(dr/'worker.npz',o/'worker.npz');shutil.copy2(dr/'metrics.json',o/'metrics.json')
        for v in ('tasks','front'):
            sub=dr/v;receipt=read(sub/'render.json');ov=orig['views'][v]
            assert receipt['inputs']==[rec['worker_sha256'],ov['camera_sha256'],ov['stage_sha256'],ov['robot_sha256']]
            assert receipt['frames']==orig['source_frames'] and receipt['max_pts_error_s']<.001 and receipt['max_camera_matrix_error']<1e-7
            assert sha(sub/'extrinsics.npz')==receipt['inputs'][1] and sha(sub/'pair.mp4')==receipt['output_sha256']
            target=o/v;target.mkdir(exist_ok=True)
            for name in ['input.json','extrinsics.npz','render.json','pair.mp4']:shutil.copy2(sub/name,target/name)
            cfg['views'][v]={**ov,'input':read(sub/'input.json'),'frames':receipt['frames'],'video_sha256':receipt['output_sha256']}
            media[key+('-front' if v=='front' else '')]=sub/'pair.mp4'
        sources={path:val for val,path in [line.split(None,1) for line in (C/'source-hashes.txt').read_text().splitlines()]}
        for entry in cfg['scene_inputs']:
            assert sources[entry['path'].removeprefix(cfg['original_run']+'/')]==entry['sha256']
        cfg['solver_dependencies_sha256']={a:b for a,b in sources.items() if not a.startswith('a1-layout/') or a.startswith('a1-layout/'+key+'/')}
        cfg['source_references']=['https://contactdb.cc.gatech.edu/contactgrasp.html','https://www.eng.yale.edu/grablab/pubs/Hang_RAL2019.pdf']
        cfg['replay_commands']={v:f'python3 replay.py {key} --run /mnt/data/pengjiaqi/egoengine-workspace/run --view {v} --output /tmp/conveyor-replay' for v in ('tasks','front')}
        cfg['contact_tests']={'near_surface_distance_mm':2.0,'edge_band_max_mm':23,'pinch_span_max_mm':35,'opposing_normal_dot_max':-.35,'relative_motion':'P95 of object-local displacement of palm and thumb/index/middle patch centroids over 10 frames','penetration':'maximum negative object SDF over native hand vertices'}
        cfg['recompute_command']=f'python3 resolve.py {key} --run {cfg["original_run"]} --output /tmp/{key}-new-ik'
        save(o/'config.json',cfg);item['config']=cfg;item['qa']['worker']=rec['worker_sha256']
        if 'package_0' in metrics:
            m=metrics['package_0']['after'];note=f"左手掌指包持 · 掌面近接 {m['palm_near_mm2']/100:.1f} cm² · 最大穿入 {m['max_depth_mm']:.1f} mm"
        else:
            x,y=[metrics[k]['after'] for k in ('cheese_0','bread_0')];note=f"外缘两面对捏 · 芝士 {x['edge_opposed_pct']:.1f}% · 面包 {y['edge_opposed_pct']:.1f}%"
        item['grip']=rec['recipe']['profile'];item['conveyor_note']=note
        item['qa']['note']=note
    for name,files in [('a1-conveyor-grip',('solve.py','polish.py','hold.py','check.py','geometry.py','tasks.json','finish.py','stance.py')),('a1-slender-grip',('audit.py','contact_gaps.py','transport.py'))]:
        d=DEST/'methods'/name;d.mkdir(exist_ok=True,parents=True)
        for file in files:shutil.copy2(folder.parent/name/file,d/file)
    shutil.copy2(folder.parent/'a1-slender-grip/replay.py',DEST/'replay.py')
    shutil.copy2(folder/'resolve.py',DEST/'resolve.py')
    page=page[:i]+json.dumps(items,ensure_ascii=False).replace('<','\\u003c').encode()+page[end:]
    anchor=b";for(const b of q('#tasks').children)"
    js=";if(m.conveyor_note){q('#details').textContent=[m.cat,m.key,m.episode,m.frames+' 帧 · 30 fps',m.conveyor_note].join('  ·  ')}".encode()
    if js not in page:
        assert page.count(anchor)==1;page=page.replace(anchor,js+anchor)
    pat=re.compile(rb'(<script type="application/octet-stream" id="media-([^"]+)">)([^<]*)(</script>)')
    tmp=PAGE.with_suffix('.conveyor.html');seen=set()
    with tmp.open('wb') as f:
        last=0
        for m in pat.finditer(page):
            key=m[2].decode()
            if key in media:
                f.write(page[last:m.start(3)]);f.write(base64.b64encode(media[key].read_bytes()));last=m.end(3);seen.add(key)
        f.write(page[last:])
    assert seen==set(media)
    del page
    reread=tmp.read_bytes();assert len(list(pat.finditer(reread)))==180
    for m in pat.finditer(reread):
        key=m[2].decode()
        if key in media:assert hashlib.sha256(base64.b64decode(m[3],validate=True)).hexdigest()==sha(media[key])
    os.replace(tmp,PAGE)
if __name__=='__main__':main(sys.argv[1:])

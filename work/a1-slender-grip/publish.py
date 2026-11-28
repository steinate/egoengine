"""Replace the two streams of each verified task in the existing single-file review page."""
import base64, hashlib, json, os, re, shutil, sys
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def put(src,dest):
    tmp=dest.with_suffix(dest.suffix+'.tmp');shutil.copyfile(src,tmp);os.replace(tmp,dest)
def jsonout(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));os.replace(tmp,p)
def install(keys):
    art=Path.home()/'Documents/Codex/artifacts'
    cache=art/'a1-slender-grip'
    down=Path.home()/'Downloads'
    page=down/'InternData-A1-A基础操作-机械臂与人手对照.html'
    output=down/'InternData-A1-细长物体抓握'
    output.mkdir(exist_ok=True)
    text=page.read_bytes()
    prefix=b'<script type="application/json" id="data">'
    ia=text.index(prefix)+len(prefix);ib=text.index(b'</script>',ia)
    items=json.loads(text[ia:ib]);assert len(items)==90
    by={item['key']:item for item in items}
    media={};rows=[]
    for k in keys:
        item=by[k]
        old=load(art/'a1-camera-release/release/final'/k/'config.json')
        folder=cache/'final'/k;report=load(folder/'config.json')
        assert report['original_worker']==old['motion']['sha256']
        assert report['worker']==sha(folder/'worker.npz')
        assert all(v['after']==0 for v in report['whole_episode_index_middle'].values())
        assert all(ev['after']['index_middle_intersection_frames']==0 for ev in report['events'])
        dest=output/k;dest.mkdir(exist_ok=True)
        cfg={j:old[j] for j in ('key','rig','simulator','episode','category','assets','layout','source_recording','source_scene','source_frames','interaction_windows','scene_inputs','original_run','default_view','official_camera_verification') if j in old}
        views={}
        for v in ('tasks','front'):
            dr=folder/v;m=load(dr/'input.json');rr=load(dr/'render.json');ov=old['views'][v]
            assert rr['inputs']==[report['worker'],ov['camera_sha256'],ov['stage_sha256'],ov['robot_sha256']]
            assert rr['inputs'][1]==sha(dr/'extrinsics.npz') and sha(dr/'pair.mp4')==rr['output_sha256']
            assert rr['frames']==old['source_frames'] and rr['max_camera_matrix_error']<1e-7 and rr['max_pts_error_s']<.001
            z=np.load(folder/'worker.npz');source=np.load(art/'a1-camera-release/release/final'/k/'worker.npz')
            assert all(np.array_equal(source[j],z[j]) for j in ('time','ego','world_transform','source_frame'))
            tag=k+('-front' if v=='front' else '');media[tag]=dr/'pair.mp4'
            vd=dest/v;vd.mkdir(exist_ok=True)
            for filename in ('pair.mp4','extrinsics.npz','input.json','render.json'):put(dr/filename,vd/filename)
            views[v]=dict(input=m,camera_sha256=rr['inputs'][1],stage_sha256=rr['inputs'][2],robot_sha256=rr['inputs'][3],video_sha256=rr['output_sha256'],frames=rr['frames'],renderer_sha256=ov.get('renderer_sha256'))
        put(folder/'worker.npz',dest/'worker.npz')
        notes=[ev['verification']['opposed_patch_pct'] for ev in report['events']]
        depths=[ev['after']['penetration_mm'] for ev in report['events']]
        gaps=[ev['after']['fingertip_gap_p95_mm'][:2] for ev in report['events']]
        wrist=max(ev['verification']['wrist_max_deg_per_frame'][0] for ev in report['events'])
        assert load(cache/'track-receipts.json')[k]==cfg['scene_inputs']
        cfg.update(schema=2,views=views,motion=dict(file='worker.npz',sha256=report['worker'],source_sha256=report['original_worker']),grasp_refit=report,
                   validation_scope='原轨迹回放，逐帧网格交叉、指腹对握和距离场。未测试关闭物体驱动后的持物能力。')
        replay={v:'cd '+old['original_run']+' && bash run_env41.sh "$PWD/a1-camera-release/render.py" "$PWD/a1-slender-grip/final/'+k+'/'+v+'"' for v in views}
        cfg['replay_commands']=replay
        cfg['contact_measurement']={'interval':'recorded hold, all frames','surface_distance_mm':2.0,'normal_dot_upper':-0.35,'outward_alignment_min':0.2,'scope':'thumb vs index or middle distal patch; mesh/SDF estimate'}
        jsonout(dest/'config.json',cfg);item['config']=cfg
        item['slender_note']=f"持物期食指与中指相交 0 帧 · 指腹对握 {min(notes):.1f}%"+(f"–{max(notes):.1f}%" if len(set(notes))>1 else '')+f" · 估算最大穿入 {max(depths):.2f} mm"
        if k=='store_the_toothbrushes_part2':
            item['grip']='左手捏持牙膏软管，右手捏持牙刷柄'
        # Keep camera/scene review notes where they already applied and label their provenance.
        item['qa']['reasons']=[r for r in item['qa']['reasons'] if '当前显示上次发布' not in r]
        if k=='store_the_toothbrushes_part2':
            item['qa']['reasons'].append('右手侧向取牙刷时手肘抬高，部分抓取靠近官方机位画面边缘，请切换正面复核')
            item['qa']['reasons']=[r for r in item['qa']['reasons'] if r!='官方机位下部分侧向操作位于画面边缘，手型可切换正面复核']
        if min(notes)<90:
            item['qa']['reasons'].append('部分持物帧的指腹对握还不充分')
        item['qa']['reasons']=list(dict.fromkeys(item['qa']['reasons']))
        rows.append(dict(task=k,name=item['name'],frames=item['frames'],wrist=wrist,opposed_pct=notes,peak_depth_mm=depths,pad_gaps_p95_mm=gaps))
    text=text[:ia]+json.dumps(items,ensure_ascii=False).replace('<','\\u003c').encode()+text[ib:]
    anchor=b";for(const b of q('#tasks').children)"
    js=";if(m.slender_note){q('#details').textContent=[m.cat,m.key,m.episode,m.frames+' 帧 · 30 fps',m.slender_note].join('  ·  ')}".encode()
    if js not in text:
        assert text.count(anchor)==1
        text=text.replace(anchor,js+anchor)
    pattern=re.compile(rb'(<script type="application/octet-stream" id="media-([^"]+)">)([^<]*)(</script>)')
    seen=set();tmp=page.with_suffix('.checked.html')
    with tmp.open('wb') as dst:
        last=0
        for match in pattern.finditer(text):
            key=match[2].decode()
            if key not in media:continue
            dst.write(text[last:match.start(3)]);dst.write(base64.b64encode(media[key].read_bytes()));last=match.end(3);seen.add(key)
        dst.write(text[last:])
    assert seen==set(media)
    with tmp.open('rb') as f:
        for line in f:
            if line.startswith(b'<script type="application/octet-stream"'):
                m=pattern.search(line)
                if m and m[2].decode() in seen:
                    key=m[2].decode()
                    assert hashlib.sha256(base64.b64decode(m[3],validate=True)).hexdigest()==sha(media[key])
                    seen.remove(key)
    assert not seen
    tmp.replace(page)
    jsonout(output/'任务与复核指标.json',rows)
    print(page,len(rows),len(media),sum(r['frames'] for r in rows),flush=True)
if __name__=='__main__':install(sys.argv[1:])

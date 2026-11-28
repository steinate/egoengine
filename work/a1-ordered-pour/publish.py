"""Install exact reviewed camera and pose bytes; keep the free-body result visible on both pages."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-parcel-smooth'))
from publish_basic import pub
art=Path.home()/'Documents/Codex/artifacts/a1-ordered-pour'
variants={'pour_water_left_arm':'ordered_glide','pour_water_right_arm':'ordered_join','pour_Baijiu_left_arm':'ordered_reach','pour_Baijiu_right_arm':'ordered_glide','pour_redwine_left_arm':'ordered_absorb','pour_redwine_right_arm':'ordered_glide'}
def load(p):return json.loads(p.read_text())
def prepare(k):
    d=art/k;cfg=load(d/'config.json');digest=pub.sha(d/'worker.npz');v=load(d/'video.json');q=cfg['ordered_grasp'];assert cfg['published_variant']==variants[k] and digest==cfg['worker_sha256']==v['motion'] and v['sha']==pub.sha(d/'triplet.mp4')
    assert not q['base_issues'] and q['finger_order_min_mm']>=8 and q['opposed_pad_frames']==q['frames']
    assert not any(cfg['audit']['cross'].values()) and not any(x['missing_opposition'] for x in cfg['audit']['events'])
    tests={n:load(d/(n+'.json')) for n in ['capacity','load','pad_load','coupled_load']};assert all(u['worker_sha256']==digest for u in tests.values())
    assert tests['capacity']['support_025kg_frames']==q['frames']
    phase=cfg['visibility'];outside=phase['outside_frames'];target='竖直壶把中段' if 'water' in k else ('白酒瓶颈' if 'Baijiu' in k else '醒酒器颈部')
    grip=f"{target} · 拇指对握，四指依次排列"
    note=f"{target}。握持 {q['frames']} 帧，相邻指腹沿握持轴间距最小 {q['finger_order_min_mm']:.1f} 毫米，全片未检出指间网格相交。"
    if 'water' in k:
        assert q['palm_and_digit_frames']==q['frames']
        note+=f"掌面与把手外侧、指腹与内侧全程近接。"
    result=tests['load']['after']['passed'] or tests['pad_load']['passed'] or tests['coupled_load']['passed']
    note+=('250 克自由刚体试验通过。' if result else '250 克静态承重估计通过，关闭物体驱动后全程倾倒未通过。')
    if 'water' in k:note+=' 原水壶在松手附近有快速位姿变化，手腕仍跟随这段动作。'
    previous=cfg['world_motion_before']['Hand']['peak_accel_mm']
    current=cfg['world_motion_after']['Hand']['peak_accel_mm']
    note+=f' 全片腕部平移加速度峰值由 {previous:.2f} 变为 {current:.2f} 毫米/帧²。'
    if outside:note+=f'官方头部机位有 {outside} 个握持帧的拇、食、中指指垫中心全部出画，可切换正面查看。'
    name=('倒水' if 'water' in k else ('倒白酒' if 'Baijiu' in k else '倒红酒'))+('-左手' if 'left' in k else '-右手')
    recipe=dict(cfg,physics=tests,validation_note=note,source_implementations=['https://github.com/facebookresearch/ContactOpt','https://github.com/facebookresearch/spider'],order_definition='In the vessel frame, the index, middle, ring and little pad centroids must preserve anatomical order along the grip axis; minimum separation is 8 mm. This applies to cylindrical power grasps. Thumb opposition and complete native mesh intersections are checked separately.',contact_tolerance_mm=2.5)
    (d/'ik.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2));return d,digest,v,grip,note,name,recipe
def install(k,prepared):
    d,m,v,grip,note,name,cfg=prepared;bundle=pub.dl/('InternData-A1-'+name+'-有序握持IK.zip')
    files=[(d/'ik.json','config.json'),(HERE.parent/'a1-slice-pinch/play_saved.py','play_saved.py')]
    files.extend((d/n,n) for n in ['worker.npz','video.json','verified.json','contact.npz','capacity.json','load.json','pad_load.json','coupled_load.json','capacity_kg.npy','probe.npz','sites.npz'])
    files.extend((d/view/n,view+'/'+n) for view in ['tasks','front'] for n in ['input.json','extrinsics.npz','render.json'])
    files.extend((f,'solver/'+f.name) for f in HERE.glob('*.py') if f.stem not in ['publish','diagnose','locate','collect','detail','jitter'])
    pub.compress(bundle,files)
    def dual(row):
        old=row['config'];c={n:old[n] for n in ('key','rig','simulator','source_recording','source_scene','episode','source_frames','category','interaction_windows','original_run','layout','default_view','scene_inputs','assets','official_camera_verification','views') if n in old}
        for view in ['tasks','front']:
            rec=load(d/view/'render.json');a=c['views'][view];assert rec['inputs']==[m,a['camera_sha256'],a['stage_sha256'],a['robot_sha256']] and rec['max_camera_matrix_error']<1.e-7 and rec['output_sha256']==pub.sha(d/view/'pair.mp4')
            a.update(input=cfg['render_views'][view],video_sha256=rec['output_sha256'])
        row.update(grip=grip,conveyor_note=note,config=dict(c,motion={'sha256':m,'file':'worker.npz'},ik=cfg,archive=bundle.name));row['qa'].update(worker=m,note=note)
        row.pop('pushNote',None);row.pop('humanReview',None)
    def triple(row):
        row.update(grip=grip,graspReview='已替换 · '+note);row.pop('pourCheck',None);row.pop('humanReview',None)
    pub.patch_page(pub.dl/'InternData-A1-A基础操作-机械臂与人手对照.html',{'media-'+k:d/'tasks/pair.mp4','media-'+k+'-front':d/'front/pair.mp4'},dual,task=k)
    pub.patch_page(pub.dl/'InternData-A1-90项操作对照-分享版.html',{'media-'+k:d/'triplet.mp4'},triple,task=k)
    return dict(key=k,worker=m,triplet=v['sha'],archive=bundle.name)
def main():
    data={k:prepare(k) for k in variants}
    result=[install(k,d) for k,d in data.items()]
    share=pub.dl/'InternData-A1-90项操作对照-分享版.html';pub.compress(share.with_suffix('.zip'),[(share,share.name)])
    (art/'published.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()

"""Update the verified camera and motion together on both offline pages."""
from pathlib import Path
import json,sys,hashlib
work=Path(__file__).resolve().parents[1];sys.path.insert(0,str(work/'a1-parcel-smooth'))
from publish_basic import pub
art=Path.home()/'Documents/Codex/artifacts/a1-handle-wrap'
def publish(k):
    d=art/k;cfg=json.loads((d/'config.json').read_text());m=pub.sha(d/'worker.npz');assert cfg['worker_sha256']==m
    res=cfg['handle_contact'];assert res['worker_sha256']==m;free=json.loads((d/'free.json').read_text())
    pressure=json.loads((d/'pressure.json').read_text())
    assert pressure['worker_sha256']==m and res['opposed_frames']==res['frames']
    assert not any(cfg['audit']['cross'].values()) and all(not e['missing_opposition'] for e in cfg['audit']['events'])
    assert not cfg['geometry_gate']['joints']['frames'] and all(not e['penetration'] and e['early_motion'] is None for e in cfg['geometry_gate']['events'])
    cfg=dict(cfg,pressure_test=pressure,free_body_test={'assumptions':'0.25 kg rigid kettle, friction 0.6, native segment hulls, hand drives only', 'result':free})
    cfg['measurement']={'before':cfg['baseline'],'after':res}
    note=f"掌面贴壶把外侧，四指向把手内侧弯曲。{res['opposed_frames']}/{res['frames']} 帧同时测到外侧掌面、拇指和至少三根内侧指腹。"
    note+=('无驱动全程倾倒试验通过。' if free[str(res['frames'])]['hand']['passed'] else '无驱动全程试验未能复现原倾倒轨迹。')
    if pressure['hand']['passed']:note+='加入指腹主动预紧后，无物体驱动试验通过。'
    else:
        movement=pressure['hand']
        note+=f"手部预紧试验全程接触比例 {movement['contact_fraction']:.0%}，壶的位置最大偏差 {movement['max_carry_error_mm']/10:.1f} 厘米。"
    outside=cfg['pad_visibility']['outside_frames']
    note+=f'原头部机位有 {outside} 帧拍不到拇、食、中指指垫中心，可切换正面查看。'
    archive=pub.dl/('InternData-A1-倒水-'+('左手' if k.endswith('left_arm') else '右手')+'-壶把IK.zip')
    cfg['sources']=['https://github.com/facebookresearch/ContactOpt','https://github.com/facebookresearch/spider'];(d/'ik.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    scripts=Path(__file__).resolve().parent
    recipe=[(scripts/name,'solver/'+name) for name in ['handle.py','contours.py','fit_handle.py','fit.py','bake.py','ik2.py','transition.py','path.py','settle.py','support_check.py','probe.py','pressure.py','test_pressure.py','test_free.py']]
    recipe.append((work/'a1-basic-review/quality/dynamic_passive.py','solver/dynamic_passive.py'))
    pub.compress(archive,recipe+[(d/'pressure.json','pressure.json'),(d/'forces.npz','forces.npz'),(d/'probe.npz','probe.npz'),(d/'ik.json','config.json'),(d/'worker.npz','worker.npz'),(d/'video.json','video.json'),(d/'surface_load.npz','surface_load.npz'),(d/'free.json','free.json'),(work/'a1-slice-pinch/play_saved.py','play_saved.py')]+[(d/view/n,view+'/'+n) for view in ['tasks','front'] for n in ['extrinsics.npz','input.json','render.json']])
    def dual(row):
        orig=row['config'];c={n:orig[n] for n in ['key','source_recording','source_scene','episode','source_frames','category','interaction_windows','original_run','default_view','layout','scene_inputs','assets','rig','simulator','views','official_camera_verification']}
        for view in ['tasks','front']:
            rc=json.loads((d/view/'render.json').read_text());a=c['views'][view]
            assert rc['inputs']==[m,a['camera_sha256'],a['stage_sha256'],a['robot_sha256']] and rc['output_sha256']==pub.sha(d/view/'pair.mp4')
            a.update(input=cfg['render_views'][view],video_sha256=rc['output_sha256'])
        row.update(config=dict(c,ik=cfg,archive=archive.name,motion={'file':'worker.npz','sha256':m}),conveyor_note=note,grip='壶把内侧指腹与外侧掌面');row['qa'].update(worker=m,note=note)
    def triple(row):
        row.pop('pourCheck',None)
        row['reasons']=[r for r in row.get('reasons',[]) if r!='操作出画']
        if any(b-a+1>=15 for a,b in cfg['pad_visibility']['intervals']):row['reasons'].append('操作出画')
        row.update(status='待复核' if row['reasons'] else '几何复验通过')
        row.update(grip='壶把内侧指腹与外侧掌面',graspReview='已替换 · '+note)
    
    pub.patch_page(pub.dl/'InternData-A1-A基础操作-机械臂与人手对照.html',{'media-'+k:d/'tasks/pair.mp4','media-'+k+'-front':d/'front/pair.mp4'},dual,task=k)
    pub.patch_page(pub.dl/'InternData-A1-90项操作对照-分享版.html',{'media-'+k:d/'triplet.mp4'},triple,task=k)
    (d/'published.json').write_text(json.dumps(dict(worker=m,triplet=pub.sha(d/'triplet.mp4'),views=list(cfg['render_views']))))
if __name__=='__main__':
    for k in sys.argv[1:]:publish(k)
    share=pub.dl/'InternData-A1-90项操作对照-分享版.html';pub.compress(share.with_suffix('.zip'),[(share,share.name)])

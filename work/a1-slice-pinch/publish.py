"""Install the exact reviewed sandwich media and a self-contained native motion recipe."""
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'a1-parcel-smooth'))
from publish_basic import pub,art
from mark_review import main as mark_parcel
key='pick_ham_sandwich_on_conveyor';d=art/'released'/key;extra=art.parent/'a1-slice-pinch/shoulder'
def go():
    cfg=json.loads((d/'config.json').read_text());probe=json.loads((extra/'pad_probe.json').read_text());motion=pub.sha(d/'worker.npz')
    assert motion==cfg['worker_sha256']==probe['worker_sha256']
    assert not any(cfg['audit']['cross'].values()) and not cfg['geometry_gate']['joints']['frames']
    assert all(not e['missing_opposition'] for e in cfg['audit']['events'])
    assert all(not e['penetration'] and e['early_motion'] is None for e in cfg['geometry_gate']['events'])
    assert not any(cfg['geometry_gate']['table'].values())
    for name,e in probe['events'].items():
        assert e['3.5']['passed'] and e['3.5']['load_contact_frames']==75 and e['no_hand']['load_contact_frames']==0,name
    carry=json.loads((extra/'feedback-carry-3.5.json').read_text())
    recipe=cfg|dict(whole_hold_free_object=carry,final_geometry=json.loads((extra/'final_measurements.json').read_text()),distal_pad_physics=probe,physics_scope='75 frames per pick under gravity; force-controlled compliant distal pads, rigid convex food pieces, 3.5 N thumb preload; object constrained only in setup before release',source_implementations=['https://github.com/facebookresearch/ContactOpt','https://github.com/facebookresearch/spider'])
    (extra/'ik-config.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2))
    note='右手夹芝士片、左手夹面包片。拇指与四指分居薄片两面。928 帧双手无指间相交，两次均通过 75 帧柔顺指腹无驱动提取试验。延长到片尾，芝士滑落，面包仍有接触但姿态偏离。成片沿用原物体轨迹。'
    bundle=pub.dl/'InternData-A1-传送带取三明治-IK配置.zip'
    def dual(row):
        old=row['config'];c={n:old[n] for n in ('key','rig','simulator','episode','source_frames','source_recording','source_scene','layout','category','interaction_windows','scene_inputs','assets','original_run','default_view','official_camera_verification','views')}
        for v in ('tasks','front'):
            m=json.loads((d/v/'render.json').read_text());view=c['views'][v];assert m['inputs']==[motion,view['camera_sha256'],view['stage_sha256'],view['robot_sha256']] and m['output_sha256']==pub.sha(d/v/'pair.mp4')
            view.update(input=cfg['render_views'][v],video_sha256=m['output_sha256'])
        row.update(grip='芝士片与面包片薄边的对向指腹',conveyor_note=note,config=dict(c,ik=recipe,motion={'sha256':motion,'file':'worker.npz'},archive=bundle.name));row['qa'].update(note=note,worker=motion)
    def triple(row):row.update(grip='芝士片与面包片薄边的对向指腹',graspReview='已替换 · '+note)
    files=[(extra/'feedback-carry-3.5.json','whole-hold-free-object.json'),(here/'play_saved.py','play_saved.py'),(extra/'final_measurements.json','geometry.json'),(extra/'ik-config.json','config.json'),(d/'worker.npz','worker.npz'),(extra/'pad_probe.json','contact-test.json'),(d/'video.json','video.json')]
    files.extend((d/v/n,v+'/'+n) for n in ('extrinsics.npz','input.json','render.json') for v in ('tasks','front'))
    files.extend((p,'solver/'+p.name) for p in here.glob('*.py') if p.stem not in ('publish','fetch'))
    pub.compress(bundle,files)
    pub.patch_page(pub.dl/'InternData-A1-A基础操作-机械臂与人手对照.html',{'media-'+key:d/'tasks/pair.mp4','media-'+key+'-front':d/'front/pair.mp4'},dual,task=key)
    share=pub.dl/'InternData-A1-90项操作对照-分享版.html';pub.patch_page(share,{'media-'+key:d/'triplet.mp4'},triple,task=key)
    mark_parcel()
    if (pub.dl/'InternData-A1-已验收任务/02-从传送带取火腿三明治-4faea07e/approval.json').exists():
        from approve import apply
        apply()
if __name__=='__main__':go()

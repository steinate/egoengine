"""Install both verified camera recordings in the original two-view task browser."""
import sys,hashlib,json
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
path=Path(__file__).resolve().parents[1]/'a1-drawer-register/publish.py'
spec=spec_from_file_location('review_page',path);pub=module_from_spec(spec);spec.loader.exec_module(pub)
key='pick_the_package_on_conveyor';art=Path.home()/'Documents/Codex/artifacts/a1-all-grasps'
d=art/'released'/key
def main():
    cfg=json.loads((d/'config.json').read_text());assert cfg['published_variant']=='parcel_glide' and pub.sha(d/'worker.npz')==cfg['worker_sha256']
    m=cfg['smoothness'];numbers=[m[when]['Clavicle']['contact']['step_deg'] for when in ('before','after')]
    note=f'包裹接触与抬起已平滑。接触前后锁骨单帧峰值 {numbers[0]:.1f}° → {numbers[1]:.1f}°，106 帧握持段逐帧复核。'
    def update(r):
        old=r['config'];c={k:old[k] for k in ('key','rig','simulator','episode','source_frames','source_recording','source_scene','layout','category','interaction_windows','scene_inputs','assets','original_run','default_view','official_camera_verification','views')}
        for view in ('tasks','front'):
            rr=json.loads((d/view/'render.json').read_text());v=c['views'][view]
            assert rr['inputs']==[cfg['worker_sha256'],v['camera_sha256'],v['stage_sha256'],v['robot_sha256']] and rr['output_sha256']==pub.sha(d/view/'pair.mp4')
            v.update(input=cfg['render_views'][view],video_sha256=rr['output_sha256'])
        c.update(ik=cfg,motion=dict(file='worker.npz',sha256=cfg['worker_sha256'],archive_path=f'poses/published/{key}/worker.npz'))
        r.update(config=c,conveyor_note=note);r['qa'].update(worker=cfg['worker_sha256'],note=note)
    pub.patch_page(pub.dl/'InternData-A1-A基础操作-机械臂与人手对照.html',{'media-'+key:d/'tasks/pair.mp4','media-'+key+'-front':d/'front/pair.mp4'},update,task=key)
if __name__=='__main__':main()

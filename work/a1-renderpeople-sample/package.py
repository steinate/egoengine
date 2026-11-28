"""Export the ego media and verify the installed videos against the episode stream."""
import json,subprocess,hashlib,shutil,zipfile
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
base=Path.home()/'Documents/Codex/artifacts'
area=base/'a1-renderpeople-sample';current=base/'a1-camera-release/release'
dest=Path.home()/'Downloads/InternData-A1-Renderpeople-样例'
dest.mkdir(parents=True,exist_ok=True)
tasks={'hang_the_cup_on_rack_left_arm':'左手挂杯','insert_the_markpen_in_penholder_right_arm':'右手插记号笔'}
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def frames(path):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:frame=best_effort_timestamp_time','-of','json',path]))
    return (d['streams'][0],np.array([float(f['best_effort_timestamp_time']) for f in d['frames']]))
rows=[]
bundle=dest/'复现配置.zip'
with zipfile.ZipFile(bundle.with_suffix('.tmp'), 'w',zipfile.ZIP_DEFLATED) as z:
    for name in ('extract_rig','retarget','sample_skin','prepare_episode','prepare_renderer','textures','package','render'):
        z.write(here/(name+'.py'),'code/'+name+'.py')
    for person in ('carla','eric'):
        for key,title in tasks.items():
            d=area/'incoming'/person/key
            m=json.loads((d/'input.json').read_text());receipt=json.loads((d/'render.json').read_text())
            c=json.loads((current/'final'/key/'config.json').read_text())
            # Motion, scene, robot video, timestamp and official optical transform must still match.
            view=c['default_view'];v=c['views'][view];cal=current/'review'/view/key/'extrinsics.npz'
            assert receipt['inputs']==[c['motion']['sha256'],sha(cal),v['stage_sha256'],v['robot_sha256']]
            assert receipt['max_camera_matrix_error']<1e-7 and receipt['max_pts_error_s']<.001
            assert receipt['external_surface']==m['renderpeople']
            assert receipt['output_sha256']==sha(d/'pair.mp4')
            official=np.load(cal)['timestamp_s'];t=official-official[0]
            pose=area/'staging'/person/key/'pose.npz'
            assert sha(pose)==m['renderpeople']['pose_sha256']
            w=(current/'final'/key/'worker.npz')
            output=dest/(person.capitalize()+'-'+title+'.mp4')
            subprocess.run(['ffmpeg','-y','-v','error','-i',d/'pair.mp4','-vf','crop=640:360:640:0','-fps_mode','passthrough','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',output],check=True)
            for file,width in [(d/'pair.mp4',1280),(output,640)]:
                stream,pts=frames(file)
                assert stream=={'width':width,'height':360} and len(pts)==m['frames'] and np.max(abs(pts-t))<.001
            pd=dest/'机械臂对照';pd.mkdir(exist_ok=True)
            shutil.copyfile(d/'pair.mp4',pd/output.name)
            task_dir=person+'/'+key+'/'
            for file in (d/'input.json',d/'render.json',pose):z.write(file,task_dir+file.name)
            if person=='carla':
                z.write(cal,'episodes/'+key+'/extrinsics.npz');z.write(w,'episodes/'+key+'/worker.npz')
                z.write(current/'final'/key/'config.json','episodes/'+key+'/reference.json')
            rows.append(dict(person=person,task=key,frames=len(t),ego_sha256=sha(output),pair_sha256=receipt['output_sha256'],preview='Internal asset and retargeting evaluation, recorded object motion'))
    digests={p:sha(dest/'资产'/(p.capitalize()+'-FBX.zip')) for p in ('carla','eric')}
    z.writestr('manifest.json',json.dumps(dict(assets=digests,asset_population=['carla','claudia','eric'],seed=42,source_urls=['https://humandataset.com/sample/rp_carla_rigged_001_FBX.zip','https://renderpeople.com/sample/free/renderpeople_free_rigged_people_FBX.zip'],sample_sizes=list(tasks),episodes=rows),ensure_ascii=False,indent=2))
    for name in ('prior','skin-L','skin-R'):z.write(area/(name+'.npz'),'reference-skeleton/'+name+'.npz')
with zipfile.ZipFile(bundle.with_suffix('.tmp')) as z:assert z.testzip() is None
bundle.with_suffix('.tmp').replace(bundle)
print('Verified',len(rows),'ego videos and synchronized pairs;',sum(r['frames'] for r in rows),'frames across all previews')

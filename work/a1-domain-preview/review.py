"""Validate downloaded render receipts and build the two full-length comparison films."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageFont

workspace = Path(__file__).resolve().parent
cache = Path.home()/'Documents/Codex/artifacts'
incoming = cache/'a1-domain-preview'
assets = cache/'a1-renderpeople-sample/assets'
samples = Path.home()/'Downloads/InternData-A1-Renderpeople-样例'
output = Path.home()/'Downloads/InternData-A1-随机化预览'
tasks = [('hang_the_cup_on_rack_left_arm','左手挂杯','l',114,329),
         ('insert_the_markpen_in_penholder_right_arm','右手插记号笔','r',217,499)]

def run(args):
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y',*map(str,args)],check=True)

def check_movie(path, times, width, height):
    fields='stream=width,height:frame=best_effort_timestamp_time'
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',fields,'-of','json',path])
    data=json.loads(raw)
    assert (data['streams'][0]['width'],data['streams'][0]['height'])==(width,height)
    pts=np.array([float(f['best_effort_timestamp_time']) for f in data['frames']])
    np.testing.assert_allclose(pts,times-times[0],atol=.0001,rtol=0)

def check_tips(rig, matrices, cal, side, hold):
    from visibility import native_tips, coverage
    return coverage(native_tips(rig,matrices[hold],side),cal['T_camera_cv_from_world'][hold],cal['K_fx_fy_cx_cy'][hold])

output.mkdir(parents=True,exist_ok=True)
header=Image.new('RGB',(1920,48),(24,43,36))
draw=ImageDraw.Draw(header)
font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',24)
for k,title in enumerate(('基准 · Carla · 官方头部机位','种子 19 · Carla · 木纹桌面','种子 16 · Eric · 蓝色桌面')):
    draw.text((640*k+320,23),title,font=font,anchor='mm',fill='white')
header.save(incoming/'header.png')
report=[]
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

with ZipFile(samples/'复现配置.zip') as originals, ZipFile(output/'随机化配置.zip','w',ZIP_DEFLATED) as bundle:
    for script in workspace.glob('*.py'):
        bundle.write(script,'code/'+script.name)
    bundle.write(workspace/'audit.rb','code/audit.rb')
    bundle.write(workspace/'replay.txt','replay.txt')
    bundle.write(incoming/'upstream-configs.json','upstream-configs.json')
    for task,label,side,start,end in tasks:
        calname=f'episodes/{task}/extrinsics.npz'
        base_bytes=originals.read(calname)
        bundle.writestr(calname,base_bytes)
        baseline=np.load(BytesIO(base_bytes))
        times=baseline['timestamp_s']
        vids=[samples/f'Carla-{label}.mp4']
        objects=None
        for seed in (19,16):
            d=incoming/f'seed-{seed}'/task
            r=json.loads((d/'render.json').read_text())
            domain=r['domain'];person=domain['person']
            assert sha(d/'pair.mp4')==r['output_sha256']
            assert domain['source_camera_sha256']==hashlib.sha256(base_bytes).hexdigest()
            assert r['max_camera_matrix_error']<1e-7 and r['max_pts_error_s']<.001
            if objects is not None: assert objects==r['object_transform_sha256']
            objects=r['object_transform_sha256']
            cal=np.load(d/'extrinsics.npz')
            for field in ('timestamp_s','K_fx_fy_cx_cy'): np.testing.assert_array_equal(cal[field],baseline[field])
            np.testing.assert_allclose(cal['T_world_from_camera_cv'],baseline['T_world_from_camera_cv']@np.array(domain['optical_delta']),atol=1e-10,rtol=0)
            posefile=f'{person}/{task}/pose.npz'
            pose_bytes=originals.read(posefile)
            assert hashlib.sha256(pose_bytes).hexdigest()==r['external_surface']['pose_sha256']
            fraction=check_tips(np.load(assets/person/'rig.npz'),np.load(BytesIO(pose_bytes))['matrices'],cal,side,slice(start,end))
            baseline_fraction=check_tips(np.load(assets/person/'rig.npz'),np.load(BytesIO(pose_bytes))['matrices'],baseline,side,slice(start,end))
            assert fraction >= baseline_fraction
            for file in ('input.json','render.json','extrinsics.npz'):
                bundle.write(d/file,f'seed-{seed}/{task}/{file}')
            bundle.writestr(posefile,pose_bytes)
            ego=output/f'{label}-{person.capitalize()}-{seed}.mp4'
            run(['-i',d/'pair.mp4','-vf','crop=640:360:640:0','-an','-c:v','libx264','-crf','17','-preset','fast','-movflags','+faststart',ego])
            check_movie(ego,times,640,360)
            vids.append(ego)
            report.append(dict(task=task,seed=seed,frames=len(times),hold_frames=[start,end],all_five_tips_in_frame_with_6px_margin=fraction,baseline_fraction=baseline_fraction,
                               output=ego.name,sha256=sha(ego),object_track_sha256=objects,
                               offset_mm=float(np.linalg.norm(domain['offset_mm'])),yaw_deg=domain['yaw_deg'],pitch_deg=domain['pitch_deg']))
        triptych=output/f'{label}-同步对照.mp4'
        run(['-i',vids[0],'-i',vids[1],'-i',vids[2],'-loop','1','-framerate','30','-i',incoming/'header.png',
             '-filter_complex','[0:v][1:v][2:v]hstack=inputs=3[row];[3:v][row]vstack=inputs=2:shortest=1[out]','-map','[out]','-frames:v',len(times),
             '-pix_fmt','yuv420p','-an','-c:v','libx264','-preset','fast','-crf','18','-movflags','+faststart',triptych])
        check_movie(triptych,times,1920,408)
    bundle.writestr('checks.json',json.dumps(report,indent=2))
print(json.dumps(report,indent=1))

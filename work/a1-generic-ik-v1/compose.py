"""Compose verified private renders; preserve original publication."""
from pathlib import Path
import sys,json,subprocess,hashlib
from PIL import Image,ImageDraw
import argparse
a=argparse.ArgumentParser();a.add_argument('--run',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args()
R=args.run;D=args.output;ff=R.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg';fp=ff.with_name('ffprobe')
rule=json.loads((D/'code/rule.json').read_text())
for ep in rule['episodes']:
 p=D/ep/'human';cfg=json.loads((p/'config.json').read_text());n=json.loads((p/'ego/render.json').read_text())['frames']
 for v in ['ego','front']:
  rec=json.loads((p/v/'render.json').read_text());assert rec['inputs'][0]==cfg['worker_sha256'];assert rec['inputs'][1]==hashlib.sha256((p/v/'extrinsics.npz').read_bytes()).hexdigest();assert rec['frames']==n;assert rec['max_camera_matrix_error']<1e-7;assert rec['max_pts_error_s']<.001
 output=p/'three-views.mp4'
 subprocess.run([str(ff),'-v','error','-y','-i',str(p/'ego/pair.mp4'),'-i',str(p/'front/pair.mp4'),'-filter_complex','[0:v]split[a][b];[a]crop=640:360:0:0[r];[b]crop=640:360:640:0[e];[1:v]crop=640:360:640:0[f];[r][e][f]hstack=inputs=3[v]','-map','[v]','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
 frames=sorted(set([0,cfg['events']['approach_start'],cfg['events']['contact_established_by']-12,cfg['events']['contact_established_by'],cfg['events']['closure_detected'],min(n-1,cfg['events']['closure_detected']+30),n-30,n-1]))
 sheet=Image.new('RGB',(1440,len(frames)*285),'white');draw=ImageDraw.Draw(sheet)
 for k,f in enumerate(frames):
  file=p/f'frame-{f:04d}.jpg';subprocess.run([str(ff),'-v','error','-y','-ss',str(f/30),'-i',str(output),'-frames:v','1',str(file)],check=True)
  im=Image.open(file).resize((1440,270));sheet.paste(im,(0,k*285+15));draw.text((4,k*285),f'{ep} frame {f+1}/{n}',fill='black')
 sheet.save(p/'contact-sheet.jpg');meta=json.loads(subprocess.check_output([str(fp),'-v','error','-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',str(output)]))
 assert int(meta['streams'][0]['nb_frames'])==n
 (p/'three-views.json').write_text(json.dumps({'source_worker_sha256':cfg['worker_sha256'],'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'stream':meta['streams'][0]},indent=2));print(ep,'composed',n,flush=True)

"""Build synchronized review strips at acquisition, motion onset, carry and release for every pending task."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,subprocess,io
from PIL import Image,ImageDraw
ROOT=Path.home()/'Documents/Codex/artifacts/a1-all-anatomy'
def make(row):
    k=row['key'];row=json.loads((ROOT/k/'task.json').read_text());d=ROOT/'affordance-review/visual';d.mkdir(exist_ok=True);v=ROOT/'review/videos'/(k+'.mp4');sha=hashlib.sha256(v.read_bytes()).hexdigest();out=d/(k+'.jpg')
    rec=d/(k+'.json')
    if rec.exists() and json.loads(rec.read_text()).get('video_sha256')==sha:return
    frames=set()
    for e in row['events']:
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));frames.update([max(0,a-8),a,min(b-1,e.get('motion_onset',a+8)),(a+b)//2,b-1])
    frames=sorted(frames);canvas=Image.new('RGB',(960,len(frames)*198),'#182a25');draw=ImageDraw.Draw(canvas)
    selection='+'.join('eq(n\\,'+str(f)+')' for f in frames)
    raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(v),'-vf','select='+selection+',scale=960:180','-fps_mode','passthrough','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-'])
    stride=960*180*3
    if len(raw)!=len(frames)*stride:raise ValueError((k,len(raw)//stride,frames))
    for i,f in enumerate(frames):
        image=Image.frombytes('RGB',(960,180),raw[i*stride:(i+1)*stride])
        canvas.paste(image,(0,i*198+18));draw.text((4,i*198),f'{k}  frame {f}',fill='white')
    canvas.save(out,quality=92);rec.write_text(json.dumps(dict(video_sha256=sha,frames=frames,status='awaiting_visual_inspection')))
if __name__=='__main__':
    rows=json.loads((ROOT/'index.json').read_text());approved=json.loads((ROOT/'affordance-review/human-approval.json').read_text())
    with ThreadPoolExecutor(3) as pool:list(pool.map(make,[r for r in rows if r['key'] not in approved]))

"""Inspect front framing and the official recording at representative contact and release frames."""
from pathlib import Path
import json,sys,subprocess,hashlib
import numpy as np
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
area=Path.home()/'Documents/Codex/artifacts/a1-camera-release';src=area/'incoming/front';base=area/'official-preview'
out=area/'visual';out.mkdir(exist_ok=True)
def row(k):
 cfg=json.loads((base/'final'/k/'config.json').read_text());movie=src/k/'pair.mp4'
 n=cfg['views'][cfg['default_view']]['frames'];events=cfg['interaction_windows']
 times=sorted(set([0,*[(int(e.get('begin',e.get('start',0)))+int(e.get('end_exclusive',e.get('end',n))))//2 for e in events],n-1]))
 times=[times[i] for i in np.linspace(0,len(times)-1,min(len(times),4),dtype=int)]
 signature=json.loads((src/k/'render.json').read_text())['output_sha256']
 stamp=out/(k+'.sha')
 if stamp.exists() and stamp.read_text()==signature and (out/(k+'.jpg')).exists():return
 montage=Image.new('RGB',(190*len(times),236),'white');draw=ImageDraw.Draw(montage);draw.text((2,0),k,fill='black')
 for y,p in enumerate([movie,base/'review'/cfg['default_view']/k/'pair.mp4']):
  select='+'.join(f'eq(n,{t})' for t in times)
  v=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(p),'-vf',f"select='{select}',crop=640:360:640:0,scale=190:107",'-threads','1','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'])
  frames=np.frombuffer(v,'u1').reshape(-1,107,190,3);assert len(frames)==len(times)
  for i,img in enumerate(frames):montage.paste(Image.fromarray(img),(190*i,19+107*y))
 montage.save(out/(k+'.jpg'),quality=90);stamp.write_text(signature)
if __name__=='__main__':
 keys=sorted(p.parent.name for p in src.glob('*/render.json'))
 with ThreadPoolExecutor(4) as pool:list(pool.map(row,keys))
 for i in range(0,len(keys),8):
  group=keys[i:i+8];sheet=Image.new('RGB',(1120,(len(group)+1)//2*185),'white')
  for j,k in enumerate(group):
   im=Image.open(out/(k+'.jpg'));im.thumbnail((556,184));sheet.paste(im,(560*(j%2),185*(j//2)))
  sheet.save(out/('group-%02d.jpg'%i),quality=90)

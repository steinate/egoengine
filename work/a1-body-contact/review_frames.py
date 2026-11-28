"""Collect the previous deepest intrusion and contact events in the unchanged front and ego cameras."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, subprocess, sys
import numpy as np
from PIL import Image,ImageDraw
root=Path.home()/'Documents/Codex/artifacts/a1-body-contact';inc=root/'incoming';dest=root/'visual-review'
dest.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def row(k):
    dr=inc/'final'/k;cfg=read(dr/'source-config.json'); n=read(dr/'check.json')['frames']
    views=['front','eyes' if 'eyes' in cfg['views'] else cfg['default_view']]
    if views[1]=='front':views[1]='tasks'
    manifests=[inc/'review'/v/k/'render.json' for v in views]
    if not all(p.exists() for p in manifests):return False
    receipts=[read(p) for p in manifests]
    if any(r['inputs'][0]!=read(dr/'check.json')['worker'] for r in receipts):return False
    current={v:r['output_sha256'] for v,r in zip(views,receipts)}
    stamp=dest/(k+'.source.json')
    if stamp.exists() and read(stamp)==current and (dest/(k+'.jpg')).exists():return True
    prev=max(read(inc/'before'/(k+'.json')).values(),key=lambda r:r['peak_mm'])
    events=cfg['interaction_windows']; clicks=[(x.get('begin',x.get('start',0))+x.get('end_exclusive',x.get('end',n)))//2 for x in events]
    frames=list(dict.fromkeys([prev['worst'],*clicks,n-1])); frames=frames[:8]; width=210
    sheet=Image.new('RGB',(width*len(frames),260),'white');draw=ImageDraw.Draw(sheet)
    draw.text((1,0),k,fill='black')
    for v,vn in enumerate(views):
        file=inc/'review'/vn/k/'pair.mp4'
        select='+'.join('eq(n,%d)'%i for i in sorted(frames))
        data=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(file),'-vf',f"select='{select}',crop=640:360:640:0,scale={width}:118",'-fps_mode','passthrough','-threads','1','-pix_fmt','rgb24','-f','rawvideo','-'])
        images=dict(zip(sorted(frames),np.frombuffer(data,'u1').reshape(-1,118,width,3)))
        for j,t in enumerate(frames):
            sheet.paste(Image.fromarray(images[t]),(j*width,16+v*118))
            draw.text((j*width+2,17+v*118),str(t),stroke_width=1,stroke_fill='black',fill='white')
    sheet.save(dest/(k+'.jpg'),quality=90)
    stamp.write_text(json.dumps(current))
    return True
if __name__=='__main__':
    keys=sorted(p.parent.name for p in (inc/'final').glob('*/check.json') if (inc/'review/front'/p.parent.name/'pair.mp4').exists())
    with ThreadPoolExecutor(4) as pool:keys=[k for k,ok in zip(keys,pool.map(row,keys)) if ok]
    for i in range(0,len(keys),5):
        ims=[Image.open(dest/(k+'.jpg')) for k in keys[i:i+5]]
        grid=Image.new('RGB',(max(x.width for x in ims),sum(x.height for x in ims)),'white');y=0
        for im in ims:grid.paste(im,(0,y));y+=im.height
        grid.save(dest/('sheet-%02d.jpg'%i),quality=91)

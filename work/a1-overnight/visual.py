"""Decode contact onset, transport and release for every hand-object event in both human views."""
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image,ImageDraw
base=Path.home()/'Documents/Codex/artifacts/a1-overnight'
jobs=json.loads((base/'manifest.json').read_text())
def sheet(k):
    dest=base/'sheets'/f'{k}.jpg'
    if dest.exists():return
    dest.parent.mkdir(exist_ok=True)
    row=jobs[k];src=base/'review_inputs'/f'{k}.mp4'
    out=Image.new('RGB',(1152,len(row['events'])*140),'white');draw=ImageDraw.Draw(out)
    if not row['events']:raise ValueError(k)
    for j,item in enumerate(row['events']):
        e=item['window'];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
        for i,frame in enumerate([min(row['frames']-1,a+1),(a+b)//2,b-1]):
            data=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-ss',str(frame/30),'-i',str(src),'-frames:v','1','-vf','crop=1280:360:640:0,scale=384:108','-f','image2pipe','-c:v','mjpeg','-'])
            out.paste(Image.open(io.BytesIO(data)),(384*i,140*j+22))
            draw.text((384*i+4,140*j+4),f'{k}  {e["side"]}  f{frame}',fill='black')
    tmp=dest.with_suffix('.tmp');out.save(tmp,format='JPEG',quality=91);tmp.replace(dest)
if __name__=='__main__':
    active=[k for k,r in jobs.items() if not r['freeze']]
    with ThreadPoolExecutor(4) as pool:list(pool.map(sheet,active))
    print(len(active),'sheets ready')

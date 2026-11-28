"""Extract the source, ego and front at the same three interaction frames for each task."""
from prepare import A
from pathlib import Path
from PIL import Image,ImageDraw
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,hashlib,io
def inspect(r):
    k=r['key'];media=A/'review/videos'/(k+'.mp4')
    if not media.exists():return
    c=json.loads((A/k/'analysis.json').read_bytes());e=max(c['contacts'],key=lambda v:v.get('distance_p95_mm',0)+v.get('hand_depth_max_mm',0));a,b=e['start'],e['end'];frames=[a,e.get('depth_worst_frame',e.get('worst_frame',(a+b)//2)),b-1]
    d=A/'visual';p=d/(k+'.jpg');h=hashlib.sha256(media.read_bytes()).hexdigest()
    if p.exists() and (d/(k+'.sha')).read_text()==h:return
    tile=Image.new('RGB',(480,3*90+24),'white');draw=ImageDraw.Draw(tile);draw.text((2,2),k,fill='black')
    for row,f in enumerate(frames):
        raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(max(0,(f-.3)/30)),'-i',str(media),'-frames:v','1','-vf','scale=480:90','-f','image2pipe','-vcodec','png','pipe:1']);tile.paste(Image.open(io.BytesIO(raw)),(0,24+90*row))
    tile.save(p,quality=90);(d/(k+'.sha')).write_text(h)
if __name__=='__main__':
    d=A/'visual';d.mkdir(exist_ok=True);rows=json.loads((A/'index.json').read_bytes())
    with ThreadPoolExecutor(4) as pool:list(pool.map(inspect,rows))
    for i in range(0,len(rows),9):
        canvas=Image.new('RGB',(1440,882),'#ddd')
        for j,r in enumerate(rows[i:i+9]):
            p=d/(r['key']+'.jpg')
            if p.exists():canvas.paste(Image.open(p),(j%3*480,j//3*294))
        canvas.save(d/f'sheet-{i:02}.jpg',quality=91)

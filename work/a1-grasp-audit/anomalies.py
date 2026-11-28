from PIL import Image,ImageDraw
from pathlib import Path
import numpy as np,json,subprocess
r=Path.home()/'Documents/Codex/artifacts';root=r/'a1-grasp-audit';m=json.loads((r/'a1-three-view-review/entries.json').read_text());tiles=[]
for i,row in enumerate(m):
 k=row['key'];a=np.load(root/'arm'/(k+'.npz'));d=json.loads((root/'result'/(k+'.json')).read_text())
 for ev in d['events']:
    if not ev['elbow'] and not ev['arc']:continue
    s=ev['side'];b,e=max(ev['elbow'] or ev['arc'],key=lambda v:v[1]-v[0]);f=(b+e)//2
    cmd=['ffmpeg','-v','error','-ss',str(f/30),'-i',str(r/'a1-three-view-review/videos'/(k+'.mp4')),'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-']
    buf=subprocess.check_output(cmd);im=Image.frombytes('RGB',(1920,360),buf).crop((640,0,1920,360));dr=ImageDraw.Draw(im)
    pts=a[s+'uv'][f]+[640,0];dr.line([tuple(x) for x in pts],fill='orange',width=3)
    for v in pts:dr.ellipse((*tuple(v-3),*tuple(v+3)),fill='white')
    t=Image.new('RGB',(540,174),'white');t.paste(im.resize((540,152)),(0,21));ImageDraw.Draw(t).text((3,2),f"{i+1} {s} f{f}   inward {a[s+'in'][f]:.0f}mm   midline {a[s+'cross'][f]:.0f}mm",fill='black');tiles.append(t)
for off in range(0,len(tiles),10):
 out=Image.new('RGB',(1080,((min(10,len(tiles)-off)+1)//2)*174),'white')
 for j,t in enumerate(tiles[off:off+10]):out.paste(t,(j%2*540,j//2*174))
 out.save(root/f'elbows{off}.jpg')

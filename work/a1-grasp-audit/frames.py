import json,io,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
r=Path.home()/'Documents/Codex/artifacts';src=r/'a1-three-view-review';cache=r/'a1-grasp-audit';cache.mkdir(exist_ok=True);(cache/'tiles').mkdir(exist_ok=True);rows=json.loads((src/'entries.json').read_text())
def tile(pair):
 i,row=pair;k=row['key'];events=row['config']['interaction_windows'];n=row['frames'];frames=set()
 for ev in events:
    b=ev.get('start',ev.get('begin'));e=ev.get('end_exclusive',ev.get('end'));start=ev.get('motion_onset',ev.get('source_onset',b));start=min(max(start,b),e-1)
    frames.update([start,min(e-1,start+9),min(e-1,(start+e)//2)])
 selected=sorted(max(0,min(n-1,f)) for f in frames)
 # Two human views at each sampled moment, with the robot included as a reference.
 cmd=['ffmpeg','-loglevel','error','-threads','1','-i',str(src/'videos'/(k+'.mp4')),'-vf',"select='"+'+'.join(f'eq(n,{f})' for f in selected)+"',scale=570:108",'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-']
 data=subprocess.check_output(cmd);step=570*108*3;assert len(data)==len(selected)*step
 im=Image.new('RGB',(570,128*len(selected)),'#f5f4ef');draw=ImageDraw.Draw(im)
 for j,f in enumerate(selected):
    im.paste(Image.frombytes('RGB',(570,108),data[j*step:(j+1)*step]),(0,128*j+20));draw.text((4,128*j+2),f'{i+1:02d}  {k}    f{f} / {f/30:.2f}s',fill='black')
 im.save(cache/'tiles'/(k+'.jpg'),quality=85)
with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(tile,enumerate(rows)))
for i in range(0,len(rows),4):
 out=Image.new('RGB',(1140,2*3*128),'#eee');xx=ImageDraw.Draw(out)
 for j,row in enumerate(rows[i:i+4]):
    im=Image.open(cache/'tiles'/(row['key']+'.jpg'));nf=im.height//128
    # Summary grid. Full interaction-event frames stay in the task sheet.
    for l,v in enumerate([0, min(nf-1,max(1,nf//2)),nf-1]):
        out.paste(im.crop((0,v*128,570,(v+1)*128)),((j%2)*570,(j//2)*384+l*128))
 out.save(cache/f'sheet{i//4+1:02d}.jpg',quality=84)

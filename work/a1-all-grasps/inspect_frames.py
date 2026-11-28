"""Inspect decoded ego and front pixels at contact onset and during transport."""
from pathlib import Path
import subprocess,json,sys,io
from PIL import Image,ImageDraw
base=Path.home()/'Documents/Codex/artifacts/a1-all-grasps'
rows=json.loads((base/'inventory.json').read_text());done=[k for k in rows if (base/'released'/k/'video.json').is_file()]
target=base/'visual';target.mkdir(exist_ok=True)
for page in range((len(done)+5)//6):
 keys=done[page*6:page*6+6];out=Image.new('RGB',(960,len(keys)*105),'white');draw=ImageDraw.Draw(out)
 for i,k in enumerate(keys):
    r=rows[k];e=r['windows'][0];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
    for col,f in enumerate([a,(a+b)//2,b-1]):
        clip=base/'released'/k/'triplet.mp4';buf=subprocess.check_output(['ffmpeg','-loglevel','error','-ss',str(f/30.),'-i',str(clip),'-frames:v','1','-vf','crop=1280:360:640:0,scale=320:90','-f','image2pipe','-vcodec','mjpeg','-'])
        out.paste(Image.open(io.BytesIO(buf)),(320*col,105*i+15))
    draw.text((3,105*i),k+'   '+str([a,(a+b)//2,b-1]),fill='black')
 out.save(target/f'plate-{page:02}.jpg',quality=91)

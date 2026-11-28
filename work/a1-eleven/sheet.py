from pathlib import Path
from PIL import Image,ImageDraw
import json,sys
dr=Path.home()/'Documents/Codex/artifacts/a1-contact-refit-review/eleven/images'
keys=json.loads(Path(sys.argv[1]).read_text());w=540;lines=[]
for key,(v,frames) in keys.items():
 src=dr/('a1-contact-refit-v'+str(v))/key
 for f in frames if len(keys)<=2 else [frames[len(frames)//2]]:
    p=next((src/t/(str(f)+'.ppm') for t in ('tasks','aligned') if (src/t/(str(f)+'.ppm')).exists()),None);fp=src/'front'/(str(f)+'.ppm')
    if p and fp.is_file():lines.append((key,f,p,fp))
if not lines:sys.exit(1)
out=Image.new('RGB',(2*w,len(lines)*int(w*9/16+22)),'white');draw=ImageDraw.Draw(out)
for i,(k,f,p,q) in enumerate(lines):
 y=i*int(w*9/16+22);draw.text((8,y+2),f'{k} F{f}',fill='black')
 for j,z in enumerate([p,q]):out.paste(Image.open(z).resize((w,int(w*9/16))),(j*w,y+20))
out.save(sys.argv[2])

"""Audit the source pairings in the published standalone gallery and extract aligned diagnostic frames."""
import argparse
import base64
import hashlib
import json
import mmap
import re
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from io import BytesIO


def inspect(page, out):
    out.mkdir(parents=True, exist_ok=True)
    with page.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        a = data.find(b'id="data">') + 10
        rows = json.loads(data[a:data.find(b'</script>',a)])
        clips = {m[1].decode(): m.span(2) for m in re.finditer(rb'<script[^>]*id="media-([^"]+)"[^>]*>([^<]+)</script>', data)}
        findings = {}
        for m in rows:
            key, cfg = m['key'], m['config']
            shots = []
            sources = []
            audit = {}
            for v, suffix in [(m['recorded_view'], ''), ('front', '-front')]:
                view = cfg['views'][v]
                source = view['input']
                sources.append([source['key'], source['robot'],source['worker_sha256'],source['stage'],source['frames']])
                x, y = clips[key + suffix]
                blob = base64.b64decode(data[x:y], validate=True)
                audit[v] = hashlib.sha256(blob).hexdigest() == view['video_sha256']
                if not key.startswith(('pour_water','rotate_the_')): continue
                frames = [0, m['frames']//4, m['frames']//2, 3*m['frames']//4, m['frames']-1]
                with tempfile.NamedTemporaryFile(suffix='.mp4') as tmp:
                    tmp.write(blob); tmp.flush()
                    expr = '+'.join(f'eq(n\\,{i})' for i in frames)
                    png = subprocess.check_output(['ffmpeg','-loglevel','error','-i',tmp.name,'-vf',f'select={expr},scale=640:180,tile=1x5','-frames:v','1','-c:v','png','-f','image2pipe','-'])
                shots.append(Image.open(BytesIO(png)).convert('RGB'))
            findings[key] = dict(media=audit, same_inputs=sources[0]==sources[1], matching_task=all(x[0]==key for x in sources), matching_frames=all(x[-1]==m['frames'] for x in sources), episode=m['episode'])
            if shots:
                canvas=Image.new('RGB',(1020,940),'white');draw=ImageDraw.Draw(canvas)
                canvas.paste(shots[0],(54,30));canvas.paste(shots[1].crop((320,0,640,900)),(694,30))
                for i,n in enumerate(frames): draw.text((4,44+i*180),str(n),fill='black')
                for x,label in [(54,'Robot'),(374,'Worker - official camera'),(694,'Worker - front')]: draw.text((x,8),label,fill='black')
                canvas.save(out/(key+'.jpg'),quality=88)
        (out/'gallery.json').write_text(json.dumps(findings,indent=2))
        print(len(findings),'rows;',sum(all(x['media'].values()) and x['same_inputs'] and x['matching_task'] and x['matching_frames'] for x in findings.values()),'pass media/input matching')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();inspect(args.page,args.output)

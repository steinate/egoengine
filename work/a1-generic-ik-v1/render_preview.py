"""Inspect full-scene source frames without altering camera, scene or motion.

Isaac runner: render_preview.py RUN OUTPUT/episode/human/ego [.../front]
Writes explicitly diagnostic PNGs, never gallery videos or render receipts.
"""
from pathlib import Path
import os
import sys

run = Path(sys.argv.pop(1))
source = run / 'a1-camera-release/render.py'
os.environ['A1_CAMERA_RENDER_ROOT'] = str(source.parent)
text = source.read_text()
anchor = "    tmp=directory/'pair.work.mp4';enc=None"
assert text.count(anchor) == 1
insert = '''    cfg=read(directory.parent/'config.json')
    events=cfg['events']
    frames=sorted(set([0,max(0,events['contact_established_by']-10),events['contact_established_by'],events['closure_detected'],min(n-1,events['closure_detected']+20),n-1]))
    preview=directory/'diagnostic';preview.mkdir(exist_ok=True)
    for f in frames:
        pose(f)
        for _ in range(3): im=frame(f)
        im.save(preview/f'{f:05d}.png')
    ann.detach([rp.path]);rp.destroy();ctx.close_stage();app.update()
    print('PREVIEW',directory,frames,flush=True)
    return
'''
text = text.replace(anchor, insert + anchor)
exec(compile(text,str(source),'exec'),{'__name__':'__main__','__file__':str(source)})

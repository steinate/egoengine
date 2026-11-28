"""Diagnostic source-camera frames; not gallery publication or visual approval."""

import json
import os
from pathlib import Path
import sys

run = Path(sys.argv.pop(1))
source = run / "a1-camera-release/render.py"
os.environ["A1_CAMERA_RENDER_ROOT"] = str(source.parent)
text = source.read_text()
anchor = "    tmp=directory/'pair.work.mp4';enc=None"
assert text.count(anchor) == 1
insert = """    preview=directory/'diagnostic';preview.mkdir(exist_ok=True)
    frames=sorted(set([0,n//6,n//3,n//2,2*n//3,5*n//6,n-1]))
    for f in frames:
        pose(f)
        for _ in range(3): im=frame(f)
        im.save(preview/f'{f:05d}.png')
    ann.detach([rp.path]);rp.destroy();ctx.close_stage();app.update()
    print('PREVIEW',directory,frames,flush=True)
    return
"""
text = text.replace(anchor, insert + anchor)
exec(
    compile(text, str(source), "exec"),
    {"__name__": "__main__", "__file__": str(source)},
)

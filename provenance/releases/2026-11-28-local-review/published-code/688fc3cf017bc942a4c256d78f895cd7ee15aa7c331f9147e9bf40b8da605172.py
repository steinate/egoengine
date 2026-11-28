"""Add the validated particle-surface sequence to both original camera passes in the USD session layer."""
from pathlib import Path
import os,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
original=Path(os.environ.get('A1_PINNED_RENDERER',here.parent/'a1-camera-release/render.py'))
os.environ.setdefault('A1_CAMERA_RENDER_ROOT',str(original.parent))
src=original.read_text()
def patch(old,new):
    global src
    assert src.count(old)==1,(old,src.count(old));src=src.replace(old,new)
patch('    motion_check = None','    fluid_path=Path(os.environ.get("A1_BAKED_SURFACE",Path(m["worker"]).parent.parent.parent/m["key"]/"liquid"))\n    fluid_meta=read(fluid_path/"surface.json")\n    motion_check = None')
patch("if receipt.exists() and (not moving_link","if receipt.exists() and read(receipt).get('fluid_surface_sha256')==fluid_meta['geometry_sha256'] and (not moving_link")
patch('    items=[];fabric=None;src_stage=None','    from fluid_render_support import attach\n    fluid_update,fluid_sha=attach(st,fluid_path,n)\n    items=[];fabric=None;src_stage=None')
patch('        skin(i)','        fluid_update(i)\n        skin(i)')
patch('write(receipt,dict(key=m[','write(receipt,dict(fluid_surface_sha256=fluid_sha,key=m[')
exec(compile(src,str(original),'exec'),dict(__name__='__main__',__file__=str(original)))

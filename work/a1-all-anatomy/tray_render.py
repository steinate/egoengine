"""Render the final rim motion against the original cameras, robot footage, scene and clock."""
from tray_rim import *
import cube_render,subprocess
def render(k):
    cube_render.Stack=Tray;cube_render.BASE='/dev/shm/a1-loaded-rim'
    cube_render.stage(k)
    base=cube_render.BASE+'/'+k
    subprocess.run([*cube_render.SSH,'cd /mnt/data/pengjiaqi/egoengine-workspace/run && bash run_env41.sh "$PWD/a1-camera-release/render.py" '+base+'/tasks '+base+'/front >'+base+'/render.log 2>&1'],check=True)
    cube_render.fetch(k)
if __name__=='__main__':render(sys.argv[1])

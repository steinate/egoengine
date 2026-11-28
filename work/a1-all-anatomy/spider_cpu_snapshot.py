"""Private diagnostic images of the collision model; never gallery footage."""
import os
from pathlib import Path
import sys
os.environ['MUJOCO_GL']='egl'
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'spider-cpu-env'))
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw

p=Path(sys.argv[1]);run=sys.argv[2] if len(sys.argv)>2 else 'baseline'
m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m)
z=np.load(p/'scene.npz');r=np.load(p/run/'trajectory_cpu.npz')
m.vis.headlight.ambient[:]=.5;m.vis.headlight.diffuse[:]=.7
camera=mj.MjvCamera();camera.type=mj.mjtCamera.mjCAMERA_FREE
camera.azimuth=125;camera.elevation=-35;camera.distance=.4
renderer=mj.Renderer(m,height=480,width=640)
canvas=Image.new('RGB',(1280,4*510),'white');draw=ImageDraw.Draw(canvas)
for row,f in enumerate([35,110,140,min(200,len(r['frame'])-1)]):
    camera.lookat[:]=z['object_pose_ref'][r['frame'][f],0,:3]
    for column,pose in enumerate([z['qpos_ref'][r['frame'][f]],r['qpos'][f]]):
        d.qpos[:]=pose;mj.mj_forward(m,d);renderer.update_scene(d,camera)
        canvas.paste(Image.fromarray(renderer.render()),(column*640,row*510+30))
        draw.text((column*640+10,row*510+8),f"source frame {z['source_frames'][r['frame'][f]]} | {'kinematic target' if column==0 else 'passive physical rollout'}",fill='black')
canvas.save(p/run/'collision-diagnostic.jpg',quality=90)
renderer.close()
print(p/run/'collision-diagnostic.jpg')

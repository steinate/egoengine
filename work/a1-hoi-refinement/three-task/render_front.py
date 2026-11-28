"""Use the same articulated episode and skeleton as the ego render, with the full Worker mesh."""

import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
task, candidate = sys.argv[1:3]
key = {
    "drawer": "pull_the_storagefurniture_left_arm_bottom",
    "knob": "rotate_the_left_hearth_right_arm_clockwise",
}[task]
elevated = "--overview" in sys.argv
out = directory / candidate / ("front-overview" if elevated else "front")
out.mkdir(exist_ok=True)
for name in ["worker.npz", "retarget.json"]:
    dst = out / name
    if not dst.exists():
        dst.symlink_to(Path("..") / name)
src = directory.parent.parent / "a1-articulation/render_native.py"
code = src.read_text()
start = code.index("d=base/")
end = code.index("\n", start)
code = (
    code[:start]
    + f'd=Path({str(out)!r}); inp=R/"a1-five-replays"/("art_"+tag)'
    + code[end:]
)
for old, new in {
    " if True:\n  for path": " if False:\n  for path",
    "D[name].T.tolist()": "D['front'].T.tolist()",
    "CreateFocalLengthAttr(focal)": "CreateFocalLengthAttr(24.)",
    "fixed_eye=True,ego_camera_mesh='arms_and_sleeves'": "fixed_eye=False,camera='front',camera_mesh='full_worker',focal_mm=24.",
}.items():
    if code.count(old) != 1:
        raise RuntimeError("unsupported source renderer: " + old)
    code = code.replace(old, new)
if elevated:
    # Keep the existing episode cameras intact and add a stationary review camera.
    # Its optical axis lies in the original frontal plane with zero image roll.
    pivot = "views={};products=[]"
    calc = """review_front=D['front'].copy()
 direction=review_front[:3,2].copy();direction[2]=0;direction/=np.linalg.norm(direction)
 elevation=np.deg2rad(56.)
 back=direction*np.cos(elevation)+np.array([0.,0.,np.sin(elevation)])
 right=review_front[:3,0].copy();right[2]=0;right/=np.linalg.norm(right)
 review_front[:3,:3]=np.stack([right,np.cross(back,right),back],1)
 focus=D['world_transform'][:3,3]+np.array([0.,0.,1.40])+direction*.30
 review_front[:3,3]=focus+1.36*back
 views={};products=[]"""
    code = code.replace(pivot, calc, 1).replace(
        "D['front'].T.tolist()", "review_front.T.tolist()"
    )
    code = code.replace(
        "camera='front',camera_mesh=",
        "camera='frontal_overview',camera_to_world=review_front.tolist(),camera_mesh=",
    )
sys.argv = [str(src), key, "--delivery"]
exec(
    compile(code, str(src), "exec"),
    {"__file__": str(directory.parent / "render.py"), "__name__": "__main__"},
)

"""Use the exact previous Isaac camera, skinning path and source checks for each task."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
run = here.parent.parent
task = sys.argv[1]
folder = sys.argv[2] if len(sys.argv) > 2 else task
keys = {
    "drawer": "pull_the_storagefurniture_left_arm_bottom",
    "knob": "rotate_the_left_hearth_right_arm_clockwise",
    "cup": "cup",
}
tag = keys[task]
base = run / ("a1-worker-contact" if task == "cup" else "a1-articulation")
file = base / ("render_worker.py" if task == "cup" else "render_native.py")
code = file.read_text()
start = code.index("d=base/")
end = code.index("\n", start)
code = (
    code[:start]
    + f'd=Path({str(here/folder)!r}); inp=R/"a1-five-replays"/{(tag if task=="cup" else "art_"+tag)!r}'
    + code[end:]
)
if task != "cup":
    # The previous delivery renderer lives in the refinement directory; it uses that
    # directory to select the same clipped first-person mesh as the historical video.
    base = here.parent
sys.argv = ["render.py", tag, "--delivery"]
exec(
    compile(code, str(file), "exec"),
    {"__file__": str(base / "render.py"), "__name__": "__main__"},
)

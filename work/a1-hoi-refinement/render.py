"""Execute the frozen Isaac 4.1 review renderer with an isolated output root."""

import sys
from pathlib import Path

home = Path(__file__).resolve().parent
if "--delivery" not in sys.argv or "--variant" not in sys.argv:
    raise SystemExit(0)
src = home.parent / "a1-articulation/render_native.py"
code = src.read_text()
old = "inp=R/'a1-five-replays'/('art_'+tag)"
assert code.count(old) == 1
code = code.replace(
    old, "inp=(base if tag=='close_the_laptop' else R)/'a1-five-replays'/('art_'+tag)"
)
version = (
    sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "final"
)
assert version in (
    "stable-grasp",
    "stable-arm",
    "stable-guard",
    "stable-final",
    "stable-residual",
    "stable-front-residual",
    "stable-window",
    "stable-front-before",
    "stable-front-after",
    "stable-front-final",
    "surface-fit",
    "surface-clear",
    "surface-grip",
    "surface-hook",
    "surface-top",
    "surface-sheet",
    "surface-pads",
    "continuous",
    "lipside",
    "edgeaction",
    "thumb-entry",
    "thumb-entry-side",
    "thumb-detail",
    "thumb-clear",
    "thumb-clear-side",
    "thumb-lift",
    "thumb-lift-side",
    "edgeaction-side",
    "clear-motion",
    "local-motion",
    "final",
    "polished",
    "motion-polished",
    "motion",
    "contact",
    "lateral",
    "lateral-polished",
    "effort",
    "combined",
    "merged",
    "wrist-polished",
    "settled",
)
code = code.replace(
    "d=base/(tag+'-v2'",
    "d=base/(tag+'-" + version + "' if '--delivery' in sys.argv else tag+'-v2'",
)
if version.startswith("stable-"):
    cached = "if not preview and (d/'render.json').is_file() and (d/'ego.mp4').is_file():sys.exit(0)"
    assert code.count(cached) == 1
    code = code.replace(
        cached,
        """if not preview and (d/'render.json').is_file() and (d/'ego.mp4').is_file():
 receipt=json.loads((d/'render.json').read_text())
 targets={'worker_sha256':d/'worker.npz','source_trajectory_sha256':inp/'trajectory.npz','source_stage_sha256':inp/'replay.usdc'}
 if all(receipt.get(k)==hashlib.sha256(p.read_bytes()).hexdigest() for k,p in targets.items()):sys.exit(0)""",
    )
if version.startswith("stable-front-"):
    changes = {
        " if True:\n  for path": " if False:\n  for path",
        "D[name].T.tolist()": "D['front'].T.tolist()",
        "CreateFocalLengthAttr(focal)": "CreateFocalLengthAttr(24.)",
        "fixed_eye=True,ego_camera_mesh='arms_and_sleeves'": "fixed_eye=False,camera='front',camera_mesh='full_worker',focal_mm=24.",
    }
    for previous, replacement in changes.items():
        assert code.count(previous) == 1, previous
        code = code.replace(previous, replacement)
exec(
    compile(code, str(src), "exec"),
    {"__file__": str(home / "render.py"), "__name__": "__main__"},
)

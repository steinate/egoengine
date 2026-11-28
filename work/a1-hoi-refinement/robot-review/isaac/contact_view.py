"""Compose an optional wrist-and-gripper view at the identical eye pose for occluded Franka shots."""

import json
from pathlib import Path
from pxr import Usd, UsdGeom

here = Path(__file__).resolve().parent
for src in here.glob("*/prep.json"):
    info = json.loads(src.read_text())
    if info["family"] != "franka" or src.parent.name.endswith("-grip"):
        continue
    out = here / (src.parent.name + "-grip")
    out.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out / "comparison.usda"))
    stage.GetRootLayer().subLayerPaths = [str(src.parent / "comparison.usda")]
    stage.SetTimeCodesPerSecond(30)
    stage.SetEndTimeCode(info["frames"] - 1)
    prim = stage.GetPrimAtPath("/World/ReviewArms")
    hidden = []
    for p in Usd.PrimRange(prim):
        if p.GetParent().GetName()=="fr3" and p.GetName() in {f"panda_link{i}" for i in range(7)}:
            UsdGeom.Imageable(p).MakeInvisible()
            hidden.append(p.GetName())
    assert len(hidden) == 7, hidden
    if stage.GetPrimAtPath("/World/ReviewSide"):
        stage.GetPrimAtPath("/World/ReviewSide").SetActive(False)
    stage.GetRootLayer().Save()
    info["hidden_links"] = hidden
    (out / "prep.json").write_text(json.dumps(info))

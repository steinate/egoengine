from common import *

for k in keys():
    p = ROOT / "audit" / k
    rows = []
    for f in ["before", "A", "B", "C", "D", "E", "F", "G", "H"]:
        path = p / (f + "-contact.json")
        if path.exists():
            q = read(path)
            rows.append(
                "%s:%.0f/%.1f/%s/%s"
                % (
                    f,
                    q["contact_fraction"] * 100,
                    q["peak_panel_or_rod_depth_mm"],
                    q.get("longest_contact_gap_frames", "?"),
                    ",".join(q.get("bad_joints", [])),
                )
            )
    v = "eyes" if "eyes" in config(k)["views"] else "tasks"
    view = p / ("after-" + v + "-view.json")
    if view.exists():
        a = read(view)
        rows.append(
            "VIEW %.2f/%.2f"
            % (a.get("target_any_visible_fraction", -1), a["max_held_sleeve_fraction"])
        )
    print(k, *rows)

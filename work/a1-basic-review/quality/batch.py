from fit import *
import traceback
import time


def has_geometry(key):
    f = read(LAYOUT / key / "fit.json")
    if f["kind"] == "cloth":
        return True
    for k, property_path in f["paths"].items():
        path = property_path.partition(".")[0]
        if (
            path.startswith(("/World/Robot", "/World/Head"))
            or k == "0" * 32
            or "defaultgroundplane" in path.lower()
        ):
            continue
        name = k if f["kind"] == "rigid" else path.split("/")[2]
        if not (HERE / key / "objects" / name / "tri.npz").exists():
            return False
    return True


if __name__ == "__main__":
    h = Human()
    tasks = [r["key"] for r in read(LAYOUT / "tasks.json")]
    listed = sys.argv[1:]
    for key in listed or tasks:
        if not has_geometry(key):
            print("geometry incomplete", key, flush=True)
            continue
        try:
            solve(h, key, 180, 3)
        except Exception:
            print("failed", key, flush=True)
            traceback.print_exc()

from contacts import *
import traceback

if __name__ == "__main__":
    h = Human()
    for row in read(LAYOUT / "tasks.json"):
        key = row["key"]
        dr = HERE / key
        if not (dr / "candidate-audit.json").exists():
            continue
        old = dr / "contacts.json"
        if old.exists() and old.stat().st_mtime > (dr / "worker.npz").stat().st_mtime:
            continue
        try:
            verify(h, key)
            print("checked", key, flush=True)
        except Exception:
            traceback.print_exc()

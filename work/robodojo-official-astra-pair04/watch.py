"""Read episode progress without adding information to either policy."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from collect import REMOTE, SSH, collect, comparison

root=Path(sys.argv[1])
previous=None
while True:
    rows=sorted(root.glob("trial[0-9][0-9][0-9]_*"))
    calls=[(r.name,len(list(r.glob("calls/*/usage.json")))) for r in rows]
    bad=[str(p.relative_to(root)) for r in rows for p in r.glob("calls/*/transport-error.txt")]
    try:
        out=subprocess.check_output(SSH+[f"cd {REMOTE} && tail -3 scored.log && ls -d trial*/outcome.json 2>/dev/null || true"],text=True,timeout=15)
        status=(calls,bad,out)
        if status!=previous:
            print(time.strftime("%F %T"),calls, bad, out[:1400],flush=True)
            previous=status
        names=re.findall(r"^(trial\d{3}_(?:human_ego|no_demo))/outcome.json$",out,re.M)
        if any(not (root/n/"outcome.json").exists() for n in names):
            outcomes=collect(root)
            if len({r["condition"] for r in outcomes if r["outcome"]=="success"})==2:
                comparison(outcomes,root)
                break
    except (subprocess.SubprocessError,OSError,ValueError) as err:
        print(type(err).__name__,str(err)[:200],flush=True)
    time.sleep(35)

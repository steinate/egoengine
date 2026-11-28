"""Start fresh official episodes, preserve completed attempts and stop on transport faults."""
import fcntl
import json
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
workspace = root.parents[1]
task = "sort_nesting_dolls_by_size"
official = (workspace/"RoboDojo/eval_result/RoboDojo"/task/"GPT_6_Astra_Direct_EEF/arx_x5/0_official_astra_pair04")
lock = (root/"scored.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
won = set()
for report in root.glob("trial*/outcome.json"):
    row = json.loads(report.read_text())
    if row["outcome"]=="success":
        won.add(row["condition"])
if len(won)==2:
    raise SystemExit(0)
start = max([int(p.name[5:8]) for p in root.glob("trial[0-9][0-9][0-9]_*")]+[0])+1
for n in range(start,1000):
    order = ["no_demo","human_ego"] if n%2 else ["human_ego","no_demo"]
    for condition in order:
        if condition in won:
            continue
        run_id = f"trial{n:03d}_{condition}"
        out = root/run_id
        result_dir = official/run_id
        if result_dir.exists():
            raise SystemExit("Run already exists: "+run_id)
        print("START",run_id,flush=True)
        rc = subprocess.run(["bash",str(root/"episode.sh"),run_id],
                            env=dict(os.environ,PAIR_PORT="19746")).returncode
        paths = list((out/"traces").rglob("l4_inspect_transcript.json"))
        trace = json.loads(paths[0].read_text()) if len(paths)==1 else {}
        result_path = result_dir/"_result.json"
        data = json.loads(result_path.read_text()) if result_path.exists() else {}
        detail = data.get("details",{}).get("0",{})
        if rc or trace.get("failure_kind")=="infrastructure" or not trace or type(detail.get("success"))!=bool:
            outcome="infrastructure"
        else:
            outcome="success" if detail["success"] else "failure"
        row = dict(run_id=run_id,condition=condition,outcome=outcome,result=data,returncode=rc,
                   official_directory=str(result_dir),llm_calls=trace.get("llm_calls"),
                   termination_reason=trace.get("termination_reason"),error_message=trace.get("error_message"),
                   videos=[p.name for p in sorted(result_dir.glob("*.mp4"))])
        (out/"outcome.json").write_text(json.dumps(row,indent=2))
        print(json.dumps(row),flush=True)
        if outcome=="infrastructure":
            raise SystemExit("Kept interrupted run; inspect before restarting.")
        if outcome=="success":
            won.add(condition)
    if len(won)==2:
        break

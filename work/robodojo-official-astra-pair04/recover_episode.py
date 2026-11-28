"""Reconcile the disconnected official attempt before resuming fresh pairs."""
import fcntl
import json
import os
import signal
import re
import sys
import time
from pathlib import Path

root=Path(__file__).resolve().parent
results=root.parents[1]/"RoboDojo/eval_result/RoboDojo/sort_nesting_dolls_by_size/GPT_6_Astra_Direct_EEF/arx_x5/0_official_astra_pair04"
run=sys.argv[1] if len(sys.argv)>1 else "trial002_no_demo"
if not re.fullmatch(r"trial[0-9]{3}_(human_ego|no_demo)",run):
    raise ValueError("Invalid official run ID")
out=root/run
def simulator():
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if b"src/eval_client/main.py" in (proc/"cmdline").read_bytes().split(b"\0") and ("ROBODOJO_RUN_ID="+run).encode() in (proc/"environ").read_bytes().split(b"\0"):
                return int(proc.name)
        except OSError:
            pass

while True:
    if (out/"outcome.json").exists():
        break
    pid=simulator()
    if pid:
        log=(out/"simulator.log").read_text(errors="replace")
        transcripts=list(out.rglob("l4_inspect_transcript.json"))
        trace=json.loads(transcripts[0].read_text()) if transcripts else {}
        if trace.get("failure_kind")=="infrastructure" and "while unloading all plugins" in log and time.time()-(out/"simulator.log").stat().st_mtime>20:
            os.kill(pid,signal.SIGKILL)
        time.sleep(5)
        continue
    lock=(root/"scored.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        time.sleep(5)
        continue
    try:
        if (out/"outcome.json").exists():
            break
        folder=results/run
        result=folder/"_result.json"
        data=json.loads(result.read_text()) if result.exists() else {}
        ts=list(out.rglob("l4_inspect_transcript.json"))
        trace=json.loads(ts[0].read_text()) if ts else {}
        detail=data.get("details",{}).get("0",{})
        valid=detail.get("layout_id")==0 and type(detail.get("success"))==bool and trace and trace.get("failure_kind")!="infrastructure"
        status=("success" if detail["success"] else "failure") if valid else "infrastructure"
        row=dict(run_id=run,condition=run.split("_",1)[1],outcome=status,result=data,returncode=None,
                 official_directory=str(folder),llm_calls=trace.get("llm_calls"),
                 termination_reason=trace.get("termination_reason"),
                 error_message=trace.get("error_message") or (None if valid else "SSH relay was interrupted; no official score"),
                 videos=[p.name for p in sorted(folder.glob("*.mp4"))])
        (out/"outcome.json").write_text(json.dumps(row,indent=2))
        break
    finally:
        lock.close()
print((out/"outcome.json").read_text(),flush=True)

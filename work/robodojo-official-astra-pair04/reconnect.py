"""Restore the single remote relay without rerunning the interrupted episode."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from collect import REMOTE, SSH

root=Path(sys.argv[1])
attempt=sys.argv[2] if len(sys.argv)>2 else "trial002_no_demo"
if not re.fullmatch(r"trial[0-9]{3}_(?:human_ego|no_demo)",attempt):
    raise ValueError("Invalid official run ID")
source=Path(__file__).resolve().parent/"recover_episode.py"
def log(s): print(time.strftime("%F %T"),s,flush=True)
while not (root/"stop-recovery").exists():
    test=subprocess.run(SSH+["hostname"],capture_output=True,text=True)
    if test.returncode:
        log("SSH unavailable")
        time.sleep(20)
        continue
    # The relay must be ours. A persistent SSH session already providing
    # this listener may still be healthy after waking from sleep.
    def health():
        return subprocess.run(SSH+["curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:19746/"],capture_output=True,text=True).stdout=="501"
    tunnel=None
    if not health():
        tunnel=subprocess.Popen(SSH[:-1]+["-o","ExitOnForwardFailure=yes","-o","ServerAliveInterval=15","-R","127.0.0.1:19746:127.0.0.1:19745",SSH[-1],"exec sleep infinity"])
        time.sleep(1)
    if not health():
        if tunnel is not None: tunnel.terminate()
        log("SSH up; relay not ready")
        time.sleep(15)
        continue
    log("SSH and reverse relay healthy")
    try:
        subprocess.run(["scp","-q","-P","837",str(source),"root@123.57.187.96:"+REMOTE+"/"],check=True)
        result=subprocess.run(SSH+["cd "+REMOTE+" && python3 -u recover_episode.py "+attempt],text=True,capture_output=True)
        if result.returncode:
            raise RuntimeError("Could not reconcile the interrupted episode")
        log(result.stdout[-1600:])
        # pgrep uses an anchored argv pattern and run_pair also holds an exclusive flock.
        cmd=("cd "+REMOTE+" && if ! pgrep -f '^python3 -u run_pair.py$' >/dev/null; then "
             "nohup python3 -u run_pair.py >> scored.log 2>&1 </dev/null & fi")
        subprocess.run(SSH+[cmd],check=True)
        log("Fresh-pair controller active or already completed")
        while not (root/"stop-recovery").exists():
            alive=subprocess.run(SSH+["cd "+REMOTE+" && pgrep -f '^python3 -u run_pair.py$' >/dev/null"],capture_output=True)
            if alive.returncode==255:break
            if alive.returncode:sys.exit(0)
            time.sleep(25)
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
        log(str(exc))
    finally:
        if tunnel is not None:tunnel.terminate()
    time.sleep(10)

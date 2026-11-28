"""Receive complete server renders while overnight IK runs. Resume after loss of network."""
import fcntl,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
from sync import ART,HERE,SSH,ROOT,sync
from report import main as report
def receive():
    with (ART/'receive.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+12*3600
        while time.monotonic()<deadline and not (ART/'received-all').exists():
            try:
                subprocess.run([sys.executable,HERE/'sync.py'],check=True)
                subprocess.run(['bash','/tmp/grasp-load-shell',HERE/'detail.py'],check=True)
                subprocess.run([sys.executable,HERE/'report.py'],check=True)
            except Exception:traceback.print_exc()
            time.sleep(50)
if __name__=='__main__':receive()

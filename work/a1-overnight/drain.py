"""Drain final candidates after all independently running fits have finished."""
from night_run import active,HERE,OFF
import fcntl,time,subprocess,json
def run():
    with (HERE/'final-drain.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        until=time.monotonic()+12*3600
        while time.monotonic()<until:
            if any(active(s) for s in ('load_fit.py','cavity_fit.py','night_run.py','finger_tracking.py','pareto_pose.py','render_queue.py','knob_fit.py','solid_ik.py','knob_skin.py','combine.py','drawer_face.py','drawer_press.py')):time.sleep(45);continue
            with (HERE/'final-drain.log').open('a') as log:
                for script in ('support_test.py','render_queue.py'):
                    subprocess.run(['bash',str(OFF),str(HERE/script)],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
            rec=HERE/'status/late-fit-drained.json';rec.write_text(json.dumps({'finished':time.time()}));return
if __name__=='__main__':run()

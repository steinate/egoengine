"""Finish the finite set of new fits and recheck late arrivals with one Isaac render process."""
from night_run import HERE,OFF,active
import fcntl,time,json,subprocess
def run():
    with (HERE/'tail-drain.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+10*3600
        jobs=('knob_approach.py','native_bounds.py','finger_space.py','solid_ik.py','drawer_press.py','knob_fit.py','cavity_fit.py','load_fit.py','render_queue.py','drain.py','cloth_follow.py','door_escape.py','stance_reach.py','cloth_digits.py','shell_route.py','rollout_check.py','drawer_face.py')
        while time.monotonic()<deadline:
            if any(active(j) for j in jobs):time.sleep(35);continue
            with (HERE/'tail-drain.log').open('a') as log:
                for tool in ('support_test.py','render_queue.py'):
                    subprocess.run(['bash',str(OFF),str(HERE/tool)],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
            receipt=HERE/'status/tail-drained.json';receipt.write_text(json.dumps(dict(finished=time.time(),verified=len(list((HERE/'media').glob('*/*/verified.json'))))));return
if __name__=='__main__':run()

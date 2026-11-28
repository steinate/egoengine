"""Continue the one-off batch after initial fit jobs finish; rerun dependent stages on newly available poses."""
import json,os,subprocess,time,traceback,fcntl
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;OFF=HERE.parent/'a1-contact-refit/offline.sh';status=HERE/'status';status.mkdir(exist_ok=True)
def save(data):
    dest=status/'night.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(dest)
def active(filename):
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:words=p.read_bytes().split(b'\0')
        except OSError:continue
        if any(s.decode(errors='replace').split('/')[-1]==filename for s in words):return True
    return False
def run():
    lock=(HERE/'orchestrator.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'started_utc':datetime.now(timezone.utc).isoformat(),'completed_stages':[]};deadline=time.monotonic()+12*3600
    stages=[
      ('完成物体形状专用求解','solid_ik.py',{},True),
      ('全量逐帧抓持部位复验','parts.py',{},False),
      ('组合候选中的连续有效接触','combine.py',{'A1_COMBINE_VARIANT':'overnight_joint'},False),
      ('余下任务的手臂旋转分配','arm_branch.py',{},False),
      ('腕部残余限位修正','trim_joints.py',{},False),
      ('新增姿态承力抽验','support_test.py',{},False)]
    for title,script,env,wait_only in stages:
        state.update(stage=title,script=script);save(state)
        while active(script):
            if time.monotonic()>deadline:state['status']='本轮时间到，保留远程求解与已完成记录';save(state);return
            time.sleep(45)
        if not wait_only:
            with (HERE/('night-'+script+'.log')).open('a') as fp:
                code=subprocess.run(['bash',str(OFF),str(HERE/script)],cwd=HERE,env=dict(os.environ,**env),stdout=fp,stderr=subprocess.STDOUT).returncode
            state['completed_stages'].append([title,code])
        else:state['completed_stages'].append([title,'作业已退出，按每项回执判定'])
        save(state)
    state['status']='求解批次结束，保留渲染队列和各任务验收结果';save(state)
if __name__=='__main__':run()

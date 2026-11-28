"""Validate closely matched video candidates against the same passive rigs before release."""
import contextlib,fcntl,json,subprocess,sys,time
from pathlib import Path
from sync import ART,HERE,ROOT,SSH,extract

def update():
    keys=('hang_the_cup_on_rack','insert_the_flower_in_vase','insert_the_markpen_in_penholder')
    proposed=set()
    for f in ART.glob('media/*/*/video.json'):
        if f.parent.name.startswith(keys):proposed.add((f.parent.name,f.parent.parent.name))
    for family in keys:
        for side in ('left','right'):
            k=family+'_'+side+'_arm'
            if (ART/'scores/overnight_load'/(k+'.json')).is_file():proposed.add((k,'overnight_load'))
    for k,v in sorted(proposed):
        if not (k.replace('_','').isalnum() and v.replace('_','').isalnum()):continue
        d=ART/'passive'/v/k;pose=ART/'scores'/v/(k+'.json');rec=d/'result.json'
        if not pose.is_file():continue
        sha=json.loads(pose.read_text())['worker']
        if rec.exists() and json.loads(rec.read_text())['worker_sha256']==sha:continue
        # The same verified passive pieces can be used for the two hands when the asset is identical.
        cmd='cd '+ROOT+' && bash ../a1-contact-refit/offline.sh -c "from paired_probe import prepare;prepare(\''+k+'\',\''+v+'\')"'
        subprocess.run(SSH+[cmd],check=True,timeout=120)
        extract('tar cf - passive/'+v+'/'+k+'/probe.npz passive/'+v+'/'+k+'/meta.json')
        subprocess.run(['bash','/tmp/grasp-load-shell','-c','import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from passive_local import test;test(Path(sys.argv[2]))',str(HERE.parent/'a1-all-grasps'),str(d/'probe.npz')],check=True,timeout=180)
    failed={}
    for p in ART.glob('passive/*/*/result.json'):
        q=json.loads(p.read_text())
        if not q['result']['passed']:failed.setdefault(q['key'],[]).append(q['worker_sha256'])
    dest=ART/'failed-passive.json';txt=json.dumps(failed,sort_keys=True)
    # The server also uses these receipts to avoid rendering known failures again.
    dest.write_text(txt)
    subprocess.run(['scp','-q','-o','ProxyJump=none','-o','ControlPath=/tmp/a1-overnight-%C',str(dest),'aliyun:'+ROOT+'/failed-passive.tmp'],check=True,timeout=60)
    subprocess.run(SSH+['cd '+ROOT+' && mv failed-passive.tmp failed-passive.json'],check=True,timeout=20)
    subprocess.run([sys.executable,HERE/'publish.py'],check=True)
if __name__=='__main__':
    with (ART/'passive-follow.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+12*3600
        while time.monotonic()<deadline:
            try:update()
            except Exception as ex:print(repr(ex),flush=True)
            time.sleep(150)

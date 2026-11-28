"""Fetch completed receipts, copy only fully verified media, and retain interrupted work on the server."""
import io
import json
import subprocess
import tarfile
import tempfile
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-overnight'
ART=Path.home()/'Documents/Codex/artifacts/a1-overnight'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=6','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','-o','ProxyJump=none','-o','ProxyCommand=none','-S','/tmp/a1-overnight-%C','aliyun']
def extract(command):
    with tempfile.TemporaryFile() as fp:
        subprocess.run(SSH+['cd '+ROOT+' && '+command],stdout=fp,check=True,timeout=160)
        fp.seek(0)
        with tarfile.open(fileobj=fp) as t:
            for entry in t:
                n=Path(entry.name)
                if n.is_absolute() or '..' in n.parts or not entry.isfile():continue
                p=ART/n;p.parent.mkdir(exist_ok=True,parents=True)
                data=t.extractfile(entry).read()
                if p.exists() and data==p.read_bytes():continue
                tmp=p.with_suffix(p.suffix+'.pull');tmp.write_bytes(data);tmp.replace(p)
def sync():
    extract("find checks scores parts wrench scene appliance mechanics knob_skin timing cloth_relative camera_target drawer_free appliance_witness door_pressure cloth_witness lid_gravity drawer_stop leaf_diagnosis surface_equivalence -type f -name '*.json' -print0 | tar cf - --null -T -")
    extract("find status -maxdepth 1 -name '*.json' -print0 2>/dev/null | tar cf - --null -T -")
    probe="""import json,pathlib
from night_run import active
tasks={'mesh_refit_queue.py':'原生指垫与真实碰撞体联合求解','free_arm_detour.py':'退手避开微波炉与桌面','bilateral_rim.py':'按托盘凸缘分别拟合左右手','rollout_seed_selection.py':'逐个手型无驱动模拟后选取动作','slider_beam.py':'推抽屉时序力控制','shared_stance.py':'双侧肩肘在同一站位解算','cloth_contact_project.py':'整件布面与手部避碰','slider_pad_sharing.py':'抽屉承力指与支撑指分配','jacket_clearance.py':'逐帧衣袖与躯干表面贴合','pressure_patches.py':'指腹预紧与物体承重','girdle_trajectory.py':'肩胛与肘腕连续优化','load_fit.py':'承力接触面求解','cavity_fit.py':'微波炉壳体避碰','hem_fit.py':'布边与褶皱夹持','render_queue.py':'双机位重渲染','night_run.py':'全量复验','knob_fit.py':'旋钮力矩与指垫接触','solid_ik.py':'物体运动中稳定手腕','drawer_press.py':'推抽屉的指腹接触面','finger_space.py':'拇指和四指的间隙','native_bounds.py':'关节限位与接触复验','knob_approach.py':'旋钮接触前的提前转动','shell_route.py':'微波炉外壳接近路径','cloth_digits.py':'布边捏持指序','source_colliders.py':'原场景支撑检查'}
print(json.dumps([label for script,label in tasks.items() if active(script)]))
"""
    result=subprocess.run(SSH+['cd '+ROOT+' && python3 -'],input=probe,text=True,capture_output=True,timeout=20,check=True)
    activity=json.loads(result.stdout)
    with tempfile.NamedTemporaryFile(dir=ART/'status',mode='w',delete=False) as f:
        json.dump(activity,f,ensure_ascii=False)
    Path(f.name).replace(ART/'status/activity.json')
    listing="import pathlib,json;print(json.dumps({str(p):json.loads(p.read_text())['worker'] for p in pathlib.Path('media').glob('*/*/verified.json')}))"
    result=subprocess.run(SSH+['cd '+ROOT+' && python3 -'],input=listing,text=True,capture_output=True,check=True,timeout=25)
    for line,sig in json.loads(result.stdout).items():
        d=Path(line).parent
        if len(d.parts)!=3 or d.parts[0]!='media' or not all(s.replace('_','').isalnum() for s in d.parts):raise ValueError(line)
        dest=ART/d
        if not (dest/'triplet.mp4').exists() or not (dest/'video.json').exists() or json.loads((dest/'video.json').read_text()).get('motion')!=sig:
            extract("find "+str(d)+" -type f ! -name '*.log' ! -name '*.txt' -print0 | tar cf - --null -T -")
            sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
            from compose import make
            assert json.loads((dest/'verified.json').read_text())['worker']==sig
            make(dest/'verified.json')
            if (dest/'contact-detail.jpg').exists():
                (dest/'contact-detail.jpg').rename(dest/('previous-contact-'+str((dest/'contact-detail.jpg').stat().st_mtime_ns)+'.jpg'))
if __name__=='__main__':
    sync()
    from airborne_receipts import send
    send()

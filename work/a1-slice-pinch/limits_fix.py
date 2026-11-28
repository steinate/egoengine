from replay import *
from grade import joint_limits
sys.path.insert(0,str(folder))
from arm_bundle import optimize
import shutil
p=folder/v/k
if joint_limits(p/'worker.npz')['frames']:
    tmp='slice_limits';optimize(k,v,'L',tmp);q=folder/tmp/k
    if joint_limits(q/'worker.npz')['frames']:raise RuntimeError(joint_limits(q/'worker.npz'))
    cfg=read(p/'config.json');cfg['slice_pinch']['arm_limit_correction']=read(q/'config.json');shutil.copy2(q/'worker.npz',p/'worker.npz');cfg['worker_sha256']=sha(p/'worker.npz');(p/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))

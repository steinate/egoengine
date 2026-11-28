"""Run the pinned upstream sampling solver on CPU. Its rollout callback scores native Worker controls."""
from pathlib import Path
import hashlib,sys,json
here=Path(__file__).resolve().parent;run=here.parent
sys.path[:0]=[str(run/'a1-overnight/upstream/spider-1d607af'),str(run/'a1-overnight/upstream/python'),str(run/'a1-overnight/physics_py310'),str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'),str(run/'runtime41/exts/omni.isaac.core_archive/pip_prebundle')]
import torch
from spider.config import Config
from spider.optimizers import sampling
fingerprint=hashlib.sha256(Path(sampling.__file__).read_bytes()).hexdigest()
assert fingerprint=='a6797377a4040ef61f16871331761241891f3009723cddbffbb03449c160ba34'
cfg=Config();cfg.device='cpu';cfg.num_samples=12;cfg.num_trace_topk_samples=0;cfg.num_trace_uniform_samples=0;cfg.temperature=.22;cfg.use_torch_compile=False;cfg.knot_steps=1
torch.set_num_threads(1);torch.manual_seed(int(sys.argv[1]));D=8;cfg.noise_scale=torch.ones((cfg.num_samples,1,D));cfg.noise_scale[0]=0;ctrl=torch.zeros((1,D))
def batch(config,env,candidates,reference,env_param):
    print('SAMPLES '+json.dumps(candidates[:,0].tolist()),flush=True)
    score=json.loads(input());return candidates,torch.tensor(score,dtype=torch.float32),torch.zeros(len(score),dtype=torch.bool),{}
update=sampling.make_optimize_once_fn(batch)
for step in (1.,.65,.4,.20):
    ctrl,_,_=update(cfg,None,ctrl,(),env_params=[{}],sample_params={'global_noise_scale':step})
print('RESULT '+json.dumps(ctrl[0].tolist()),flush=True)

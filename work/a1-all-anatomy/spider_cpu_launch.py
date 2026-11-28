"""Run pinned upstream SPIDER without optional GUI dependencies.

Viewer hooks are replaced. Simulator, optimizer, runner, recovery and success
evaluation execute unmodified upstream source. An explicitly opt-in native
contact reward adapter is logged when enabled. The isolated dependency
directory deliberately precedes Isaac's Python packages.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import types


def main():
    root=Path(__file__).resolve().parent
    upstream=root/'spider-cpu-official'
    sys.path[:0]=[str(root/'spider-cpu-env'),str(upstream)]
    os.environ.setdefault('OMP_NUM_THREADS','1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('MUJOCO_GL','egl')
    manifest=json.loads((root/'spider-cpu-provenance.json').read_text())
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((upstream/name).read_bytes()).hexdigest()==digest,name
    import torch
    torch.set_num_threads(1)
    if len(sys.argv)>1 and sys.argv[1]=='--probe-contact':
        from spider.simulators import cpu
        from spider.config import Config
        from spider_native_guidance import NativeContactGuidance
        import numpy as np
        import mujoco
        scene=Path(sys.argv[2])
        config=Config(model_path=str(scene/'scene.xml'),data_path=str(scene/'scene.npz'),device='cpu',num_samples=4)
        env=cpu.setup_env(config,num_threads=2)
        cpu.reset_env(config,env,45)
        guide=NativeContactGuidance(scene/'native-contact.npz')
        near,measure=guide.cost(env)
        env.qpos[:,0]+=.05
        env.batch.forward(stage=int(mujoco.mjtStage.mjSTAGE_POS))
        far,_=guide.cost(env)
        assert np.all(np.isfinite(near)) and np.all(far>near+.05),(near,far)
        print(json.dumps(dict(near_cost=near.tolist(),displaced_cost=far.tolist(),
                              measures={k:v.tolist() for k,v in measure.items()})),flush=True)
        return
    if os.getenv('A1_NATIVE_CONTACT_GUIDANCE')=='1':
        from spider.simulators import cpu
        from spider_native_guidance import install
        install(cpu)
        print('CUSTOM NATIVE CONTACT GUIDANCE ENABLED: upstream tracking plus our contact reward; not the upstream reward',flush=True)
    if os.getenv('A1_NATIVE_LONG_FINGER_SYNERGY')=='1':
        from spider.simulators import cpu
        from spider_native_guidance import install_long_finger_synergy
        install_long_finger_synergy(cpu)
        print('CUSTOM NATIVE ACTION ADAPTER ENABLED: common long-finger flexion residuals',flush=True)
    viewers=types.ModuleType('spider.viewers')
    @contextlib.contextmanager
    def dummy():
        yield types.SimpleNamespace(is_running=lambda:True,sync=lambda:None,user_scn=None)
    def setup(config,*args,**kwargs):
        if config.show_viewer or config.save_video:
            raise ValueError('This launcher requires show_viewer=false and save_video=false')
        return dummy
    viewers.setup_viewer=setup
    viewers.setup_renderer=lambda *a,**kw:None
    def no_op(*a,**kw):pass
    for name in ('log_frame','render_image','update_viewer'):
        setattr(viewers,name,no_op)
    sys.modules['spider.viewers']=viewers
    if len(sys.argv)>1 and sys.argv[1]=='--test':
        import pytest
        raise SystemExit(pytest.main([str(upstream/'spider/simulators/cpu_test.py'),
            '-q','-k','not panel and not viewer and not stop_ends',*sys.argv[2:]]))
    sys.argv=[str(upstream/'examples/run_cpu.py'),*sys.argv[1:],
              'show_viewer=false','save_video=false','wait_on_finish=false']
    runpy.run_path(sys.argv[0],run_name='__main__')


if __name__=='__main__':main()

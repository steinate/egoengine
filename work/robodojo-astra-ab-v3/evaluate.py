"""Bootstrap Kit before importing numpy, torch or the policy adapter."""
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(os.environ["ROBODOJO_ROOT"]).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "XPolicyLab")]
TARGET = "XPolicyLab.policy.GPT_6_Astra_Direct_EEF.deploy"

class DeferredPolicy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        original = spec.loader
        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)
            def exec_module(self, module):
                original.exec_module(module)
                from policy_bridge import install
                install()
        spec.loader = Loader()
        return spec

sys.meta_path.insert(0, DeferredPolicy())
runpy.run_path(str(ROOT / "src/eval_client/main.py"), run_name="__main__")

"""Independently reread the episode camera through the production source reader into a separate staging area."""
from pathlib import Path
import sys,json,importlib.util,hashlib,numpy as np
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent;run=root.parent;orig=run/'a1-recorded-camera'
sys.path.insert(0,str(orig))
spec=importlib.util.spec_from_file_location('source_reader',orig/'plan.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.OUT=root/'source';reader.OUT.mkdir(exist_ok=True)
def verify(row):
 k=row['key'];d=root/'source/tasks'/k
 try:
  reader.task(row)
  cfg=json.loads((run/'a1-slim/published'/k/'config.json').read_text());src=cfg['default_view'];official=np.load(d/'extrinsics.npz');video=np.load(run/'a1-slim/published'/k/'views'/src/'extrinsics.npz')
  errors={v:float(np.max(np.abs(official[v]-video[v]))) for v in ('T_world_from_camera_cv','T_camera_cv_from_world','T_world_from_camera_usd','K_fx_fy_cx_cy','timestamp_s','frame_index')}
  assert max(errors.values())<1e-7,errors
  source=json.loads((d/'input.json').read_text());r=dict(ok=True,compared_extrinsics_sha256=hashlib.sha256((run/'a1-slim/published'/k/'views'/src/'extrinsics.npz').read_bytes()).hexdigest(),source=source['camera_source'],convention=source['convention'],episode=source['parquet'],recorded_view=src,max_abs_errors=errors)
 except Exception as e:r=dict(ok=False,error=repr(e))
 print(k,r.get('error','verified'),flush=True);return k,r
rows=[r for r in reader.read(orig/'tasks.json') if r.get('has_prior')]
results=dict(ThreadPoolExecutor(3).map(verify,rows));(root/'official.json').write_text(json.dumps(results,indent=1))

from pathlib import Path
import hashlib,json,numpy as np,os
from fit_grasps import fit as _fit

def fit(rig,sk,reference_local,reference_g,reference_object,H,field,center,Tcontact):
 h=hashlib.sha256(Path(__file__).with_name('fit_grasps.py').read_bytes())
 for v in [reference_local,reference_g,reference_object,H,center,Tcontact,sk.coef,rig['rest']]:h.update(np.ascontiguousarray(v).tobytes())
 h.update(Path(field).read_bytes());d=Path(__file__).parent/'grasp-cache';d.mkdir(exist_ok=True);p=d/(h.hexdigest()+'.json')
 if p.exists():
  z=json.loads(p.read_text());print('GRASP_CACHE',p.name,flush=True)
  return [{'H':np.array(r['H']),'grip':np.array(r['grip']),'diagnostic':r['diagnostic']} for r in z['candidates']],z['diagnostics']
 candidates,diagnostics=_fit(rig,sk,reference_local,reference_g,reference_object,H,field,center,Tcontact)
 z={'candidates':[{'H':r['H'].tolist(),'grip':r['grip'].tolist(),'diagnostic':r['diagnostic']} for r in candidates],'diagnostics':diagnostics};tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(z));tmp.replace(p);return candidates,diagnostics

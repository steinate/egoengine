from pathlib import Path
import json,numpy as np
for k in ['pour_water_left_arm','pour_water_right_arm','pour_Baijiu_left_arm','pour_Baijiu_right_arm']:
 print(k)
 rows=[]
 for p in Path('a1-grasp-side').glob('pour-*/final/'+k+'/feature-check.json'):
    q=json.loads(p.read_text());z=np.load(p.with_name('feature-frames.npz'));b,e=q['begin'],q['end'];d=z['depth']
    rows.append((p.parts[1][5:],q['opposed'],q['hold'],q['two_fingers'],q['peak_inside_mm'],q['hold_peak_mm'],np.round(np.percentile(d[b:e],[50,95]),1),int(d.argmax()),q['at_start'],q['at_motion'],q['at_tilt']))
 for r in sorted(rows,key=lambda r:(r[4]+(r[2]-r[1])*.2))[:5]:print(*r)

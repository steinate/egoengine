from pathlib import Path
import json,sys
k=sys.argv[1];rank=[]
for p in Path('a1-grasp-side').glob('pour-*/final/'+k+'/feature-check.json'):
    q=json.loads(p.read_text())
    if q['peak_inside_mm']<=3.5 and q['table_mm']>=-3 and q['at_tilt'] and q['at_start'] and q['at_motion'] and q['opposed']>=q['hold']*.95:
        rank.append((q['hold']-q['opposed']+q['peak_inside_mm']*.5,p.parts[1][5:]))
if rank:print(min(rank)[1])

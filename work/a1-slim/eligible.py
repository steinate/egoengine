from select_release import read,root
import sys
k=sys.argv[1];rows=[]
for p in root.glob('*/final/'+k+'/clearance.json'):
    if p.parts[-4]=='production':continue
    d=p.parent;stats=read(d/'shaft-check.json')['after'];ck=read(d/'check.json');ax=read(d/'axes.json');qa=read(d/'verify.json');surf=read(p)['after']
    if qa['reasons'] or not ck['limits_ok'] or max(j['max_excess_deg'] for j in ax['after'].values())>.1:continue
    if surf['shaft_inside_peak_mm']>3 or surf['table_inside_peak_mm']>2:continue
    score=(1-stats['all_four_opposed_frames']/stats['hold_frames'])*30+surf['shaft_inside_p95_mm']+surf['shaft_inside_peak_mm']*.22
    rows.append((score,d.parents[1].name))
if rows: print(min(rows)[1])

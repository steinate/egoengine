"""Evaluate candidate trajectories independently on the original thresholds."""
import sys
keys=sys.argv[1:]
from metrics import *
from grade import assess
for d in ('arm','tablemesh','housing','verified','scores'):(root/d).mkdir(exist_ok=True)
for k in keys:
    row=next(r for r in rows if r['key']==k)
    cfg=read(root/'smooth'/k/'config.json');row=dict(row,config=cfg)
    try:
        scan(row);run_timing(row);check_table(row);check_mesh(row);check_arm(row);check_body(row)
        if row['cat']=='关节机构操作':
            report=casing(row);assert 'error' not in report,report
            (root/'housing'/(k+'.json')).write_text(json.dumps(report))
        events=read(root/'result'/(k+'.json'))['events'];assert all('error' not in e for e in events),events
        stats=assess(k);(root/'scores'/(k+'.json')).write_text(json.dumps(stats,ensure_ascii=False))
        print('CHECK',k,stats['after'],stats['rejections'],flush=True)
    except Exception:traceback.print_exc();print('ERROR',k,flush=True)

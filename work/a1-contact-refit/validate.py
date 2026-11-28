"""Run the same independent collision and onset tests as the published baseline on each refit."""
import sys,time
lane,total=map(int,sys.argv[1:])
from metrics import *
import pathlib
for d in ('arm','tablemesh','housing','verified'): (root/d).mkdir(exist_ok=True)
queue=rows[:]
urgent={'sort_the_rubbish_1l2r':0,'pick_the_package_on_conveyor':1,'heat_the_food_in_the_microwave':2}
queue.sort(key=lambda r:urgent.get(r['key'],3))
queue=queue[lane::total]
while queue:
    found=False
    for original in list(queue):
        r=original
        k=r['key'];config=root/'smooth'/k/'config.json';ok=root/'verified'/(k+'.json')
        if not config.exists():continue
        if ok.exists() and read(ok).get('sha256')==read(config)['motion']['sha256']:queue.remove(original);continue
        found=True
        try:
            r=dict(r,config=read(config));scan(r);run_timing(r);check_table(r);check_mesh(r);check_arm(r);check_body(r)
            if r['cat']=='关节机构操作':
                d=casing(r);assert 'error' not in d,d
                (root/'housing'/(k+'.json')).write_text(json.dumps(d))
            for d in [read(root/'result'/(k+'.json'))['events'],[read(root/'tablemesh'/(k+'.json'))]]:assert all('error' not in x for x in d)
            ok.write_text(json.dumps({'sha256':r['config']['motion']['sha256']}));print('VERIFIED',k,flush=True)
        except Exception:traceback.print_exc();print('FAILED',k,flush=True)
        queue.remove(original)
    if queue and not found:time.sleep(2)
os._exit(0)

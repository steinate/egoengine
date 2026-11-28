"""Render independent accepted candidates through the original Isaac 4.1 renderer."""
from pathlib import Path
import concurrent.futures,json,os,subprocess,time
root=Path(__file__).resolve().parent;run=root.parent
rows={r['key']:r for r in json.loads((run/'a1-grasp-audit-1126/batch.json').read_text())}
def render(keys):
    inputs=[root/'smooth'/k/v for k in keys for v in [rows[k]['recorded_view'],'front']]
    stamp=str(time.time_ns())
    with (root/f'movies-{stamp}.log').open('w') as f:
        subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',*inputs],stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    return {k:all((root/'smooth'/k/v/'render.json').exists() for v in [rows[k]['recorded_view'],'front']) for k in keys}
with concurrent.futures.ThreadPoolExecutor(max_workers=2 if root.name.endswith('v2') else 3) as ex:
    futures={};started=set();failures={}
    while True:
        subprocess.run(['bash',root/'offline.sh',root/'grade.py'],check=True)
        scores=[json.loads(p.read_text()) for p in (root/'scores').glob('*.json')]
        for f in list(futures):
            if f.done():
                for k,success in f.result().items():
                    if not success:failures[k]=failures.get(k,0)+1;started.discard(k)
                del futures[f]
        eligible=[x for x in scores if not x['rejections'] and x['key'] not in started and not all((root/'smooth'/x['key']/v/'render.json').exists() for v in [rows[x['key']]['recorded_view'],'front']) and failures.get(x['key'],0)<2]
        eligible.sort(key=lambda x:(x['key'] not in ('sort_the_rubbish_1l2r','heat_the_food_in_the_microwave','pick_the_package_on_conveyor'),-x['net_reduced_frames']))
        while eligible and len(futures)<(2 if root.name.endswith('v2') else 3):
            keys=[x['key'] for x in eligible[:4]];eligible=eligible[4:];started.update(keys);futures[ex.submit(render,keys)]=keys
        expected=len(rows) if root.name=='a1-contact-refit' else len(list((root/'smooth').glob('*/config.json')))
        complete_input=root.name=='a1-contact-refit' or (root/'all-fits-done').exists()
        if complete_input and len(scores)==expected and not futures and not eligible:break
        time.sleep(6)
    (root/'render-failures.json').write_text(json.dumps(failures))

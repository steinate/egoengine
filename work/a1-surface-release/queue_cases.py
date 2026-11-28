import sys,subprocess,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
def one(k):
    if (root/'scores'/(k+'.json')).exists():return
    args=['bash',root/'offline.sh'];where=root/'smooth'/k/'config.json'
    with (root/(k+'.run.log')).open('w') as log:
        if not where.exists():
            if k=='heat_the_food_in_the_microwave' and (root/'microwave.log').exists():
                for i in range(600):
                    if where.exists() or 'FAILED' in (root/'microwave.log').read_text():break
                    time.sleep(1)
            if not where.exists():subprocess.run([*args,root/'fit_surface.py',k],stdout=log,stderr=log)
        if where.exists():subprocess.run([*args,root/'evaluate.py',k],stdout=log,stderr=log)
keys=list(json.loads((root/'keys.json').read_text()));keys.remove('heat_the_food_in_the_microwave');keys.insert(0,'heat_the_food_in_the_microwave')
with ThreadPoolExecutor(max_workers=7) as ex:list(ex.map(one,keys))

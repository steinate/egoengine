from pathlib import Path
import subprocess,json,sys
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent
def run(k):
    if (root/'scores'/(k+'.json')).exists():return
    with (root/(k+'.run.log')).open('w') as out:
        for cmd in ('donor.py','evaluate.py'):
            r=subprocess.run(['bash',root/'offline.sh',root/cmd,k],stdout=out,stderr=out)
            if r.returncode:break
keys=list(json.loads((root/'keys.json').read_text()));keys.remove('heat_the_food_in_the_microwave')
with ThreadPoolExecutor(6) as ex:list(ex.map(run,['heat_the_food_in_the_microwave',*keys]))
(root/'fits-finished').touch()

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,json
d=Path(__file__).resolve().parent
def one(k):
    with (d/(k+'.run.log')).open('w') as fp:
        for scr in ('pad_refine.py','evaluate.py'):
            if subprocess.run(['bash',d/'offline.sh',d/scr,k],stdout=fp,stderr=fp).returncode:return
with ThreadPoolExecutor(6) as ex:list(ex.map(one,json.loads((d/'keys.json').read_text())))

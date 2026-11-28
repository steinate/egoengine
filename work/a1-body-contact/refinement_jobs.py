"""Schedule refinements only when exact skin, contact or joint checks reject an earlier pass."""
from pathlib import Path
import subprocess,json,time
r=Path.cwd()/'a1-body-contact';run=r.parent
read=lambda p:json.loads(p.read_text())
wanted=[p.stem for p in (r/'before').glob('*.json') if max(x['peak_mm'] for x in read(p).values())>22]
running={}
while True:
    subprocess.run(['python3',r/'stage.py'],check=True)
    for key,p in list(running.items()):
        if p.poll() is not None:del running[key]
    for k in wanted:
        if (r/'final'/k).exists() or k in running:continue
        for attempt in (1,2):
            prev=r/'candidates'/str(attempt-1)/k/'check.json';done=r/'candidates'/str(attempt)/k/'check.json';log=r/f'try-{attempt}-{k}.log'
            if not prev.exists() or read(prev)['ok'] or done.exists() or log.exists():continue
            if k=='open_the_microwave_right_arm_part1' and attempt==1:continue
            if len(running)>=3:break
            with log.open('w') as f:running[k]=subprocess.Popen(['bash',run/'a1-hoi-refinement/runtime.sh',r/'plan.py',k,str(attempt)],stdout=f,stderr=subprocess.STDOUT)
            break
    if all((r/'final'/k).exists() for k in wanted):break
    time.sleep(8)

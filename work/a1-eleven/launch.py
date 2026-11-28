import json,subprocess,sys,shlex
from pathlib import Path
here=Path(__file__).resolve().parent
R='/mnt/data/pengjiaqi/egoengine-workspace/run';ssh=['ssh','-p837','root@123.57.187.96']
keys=json.loads((here/'parents.json').read_text())
for vid,mode in [(69,'swivel'),(70,'patch')]:
 d=R+'/a1-contact-refit-v'+str(vid)
 init=f'mkdir -p {d} && cd {d} && cp ../a1-contact-refit-v67/{{arms,auditgeom,evaluate,fit_surface,grade,metrics,polish}}.py . && cp ../a1-contact-refit-v67/offline.sh .'
 subprocess.run(ssh+[init],check=True)
 for name,content in [('solver.py',(here/'solver.py').read_bytes()),('keys.json',json.dumps(keys).encode()),('options.json',json.dumps({'mode':mode}).encode())]:
    subprocess.run(ssh+[f'cat > {d}/'+name],input=content,check=True)
 script="""cd DIRECTORY || exit 1
 runone() { { bash offline.sh solver.py "$1" && bash offline.sh evaluate.py "$1"; } > "$1.log" 2>&1; }
 export -f runone
 python3 -c 'import json; print("\\n".join(json.load(open("keys.json"))))' | xargs -P4 -n1 bash -c 'runone "$0"'
 """.replace('DIRECTORY',d)
 subprocess.run(ssh+[f'nohup bash -c {shlex.quote(script)} > {d}/batch.log 2>&1 < /dev/null &'],check=True)

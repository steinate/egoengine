"""Install a versioned, offline IK experiment and evaluate each task in isolation."""
import json,shlex,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
R='/mnt/data/pengjiaqi/egoengine-workspace/run';ssh=['ssh','-o','BatchMode=yes','-p837','root@123.57.187.96']
def start(v,script,options,keys):
 stage='/dev/shm/a1-eleven-stage/run'
 subprocess.run(ssh+[f'mkdir -p {stage} && for p in {R}/*; do q={stage}/$(basename "$p"); test -e "$q" || ln -s "$p" "$q"; done'],check=True)
 d=stage+'/a1-contact-refit-v'+str(v)
 subprocess.run(ssh+[f'mkdir -p {d} && cd {d} && cp ../a1-contact-refit-v67/{{arms,auditgeom,evaluate,fit_surface,grade,metrics,polish}}.py . && cp ../a1-contact-refit-v67/offline.sh .'],check=True)
 for path,content in [('solver.py',(here/'solver.py').read_bytes()),(script,(here/script).read_bytes()),('keys.json',json.dumps(keys).encode()),('options.json',json.dumps(options).encode())]:
    subprocess.run(ssh+[f'cat > {d}/{path}'],input=content,check=True)
 cmd=f'cd {d} && runone() {{ {{ bash offline.sh {script} "$1" && bash offline.sh evaluate.py "$1"; }} > "$1.log" 2>&1; }}; export -f runone; xargs -P4 -n1 bash -c \'runone "$0"\' <<< '+shlex.quote(' '.join(keys))
 subprocess.run(ssh+[f'nohup bash -c {shlex.quote(cmd)} > {d}/batch.log 2>&1 < /dev/null &'],check=True)
if __name__=='__main__':
 keys=json.loads((here/'parents.json').read_text());start(71,'stance.py',{},keys);start(72,'stance.py',{'swivel':True},keys)

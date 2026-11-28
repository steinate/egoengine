"""Render newly qualified tasks outside an active queue, retrying a single task after a batch failure."""
from accept import *
import ast,fcntl
exclude=set()
for arg in sys.argv[1:]:
    file=root/arg
    for l in file.read_text().splitlines():
        if l.startswith('queue '):exclude.update(k for k,_ in ast.literal_eval(l[6:]));break
items=[(k,v) for k in rows if k not in exclude and not k.startswith('pour_') and (v:=choose(k)) and v!='before' and not (root/'released'/k/'verified.json').is_file()]
print('queue',items,flush=True)
def work(group):
    try:render(group)
    except Exception as exc:
        print('batch retry',str(exc),flush=True)
        for item in group:
            try:render([item])
            except Exception as er:print('render error',item,str(er),flush=True)
with ThreadPoolExecutor(int(os.environ.get('RENDER_LANES','1'))) as pool:list(pool.map(work,[items[i:i+2] for i in range(0,len(items),2)]))

"""Verify the new side-by-side recording against the original episode timestamps."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,tempfile,subprocess,hashlib,os
from PIL import Image
root=Path(tempfile.gettempdir())/'a1-basic-review'
out=root/'layout-aligned';out.mkdir(exist_ok=True)
server='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-layout/'
rows=json.loads((root/'rows.json').read_text())
def timestamps(p):
    ff=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','csv=p=0',p],text=True)
    return [s.strip(' ,') for s in ff.splitlines() if s.strip(' ,')]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def package(r):
    k=r['key'];path=out/k;path.mkdir(exist_ok=True)
    # Read a single consistency snapshot so an in-flight partial render is never published.
    meta=subprocess.check_output(['ssh','-o','ConnectTimeout=12','ego-data',
        'cd '+server+k+' && python3 -c \'import json,os; f=json.load(open("fit.json")); c=json.load(open("checked.json")); a=json.load(open("layout-check.json")); assert c.get("revision")==2 and c["fit_token"]==os.stat("fit.json").st_mtime_ns; print(json.dumps([c,a,f]))\''],text=True)
    c,a,f=json.loads(meta);assert c['fit_token']==a['fit_token'] and c['frames']==a['frames']==r['frames'] and c['camera_matrix_delta']<1e-8 and a['table_edge_screen_deg']<.001 and a['maximum_source_matrix_error']<1e-5
    movie=path/'pair.mp4';audit=path/'evidence.json'
    if audit.is_file() and movie.is_file():
        old=json.loads(audit.read_text())
        if old['render']==c and old['projection']==a and old['sha256']==sha(movie):return
    for name in ('pair.mp4','preview.jpg','background.jpg'):
        tmp=path/(name+'.part')
        subprocess.run(['scp','-q','-o','ConnectTimeout=12','ego-data:'+server+k+'/'+name,tmp],check=True);tmp.replace(path/name)
    times=timestamps(movie);assert len(times)==r['frames'] and times==timestamps(root/(k+'.robot.mp4')),k
    audit.write_text(json.dumps(dict(sha256=sha(movie),render=c,projection=a,stance=f,pts_verified=True),ensure_ascii=False))
    print('LOCAL',k,len(times),flush=True)
if __name__=='__main__':
    selected=rows if len(sys.argv)==1 else [r for r in rows if r['key'] in sys.argv[1:]]
    with ThreadPoolExecutor(3) as pool:list(pool.map(package,selected))

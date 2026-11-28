import json,mmap,re,zipfile,hashlib
from pathlib import Path
D=Path.home()/'Downloads'
A=Path.home()/'Documents/Codex/artifacts/a1-all-anatomy'
remote='/mnt/data/pengjiaqi/egoengine-workspace/run/a1-all-anatomy'
page=D/'InternData-A1-A基础操作-机械臂与人手对照.html'
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    A.mkdir(exist_ok=True)
    with page.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as b:
        rows=json.loads(re.search(rb'id="data">([^<]+)</script>',b)[1])
    out=[]
    for r in rows:
        k=r['key'];p=A/k;p.mkdir(exist_ok=True)
        with zipfile.ZipFile(D/'InternData-A1-逐任务IK'/(k+'.zip')) as z:
            raw=z.read('worker.npz');digest=sha(raw);(p/'source.npz').write_bytes(raw)
            recs={}
            for v in [r['recorded_view'],'front']:
                cfg=json.loads(z.read(v+'/input.json'));record=json.loads(z.read(v+'/render.json'));cal=z.read(v+'/extrinsics.npz');assert digest==record['inputs'][0]==cfg['worker_sha256'] and sha(cal)==record['inputs'][1]
                d=p/v;d.mkdir(exist_ok=True);(d/'extrinsics.npz').write_bytes(cal)
                (d/'source.json').write_text(json.dumps(cfg));recs[v]=record['inputs']
            source=json.loads(z.read('config.json'))
        row={j:r[j] for j in ('key','cat','frames','episode','name','recorded_view')};row.update(source=digest,events=r['config'].get('interaction_windows',[]),inputs=recs)
        (p/'task.json').write_text(json.dumps(row));out.append(row)
    (A/'index.json').write_text(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()

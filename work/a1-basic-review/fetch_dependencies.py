from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,os
base=Path(__file__).resolve().parent
cache=base/'genmanip-assets'
mirror='https://hf-mirror.com/datasets/Axi404/GenManip-Assets-IROS_Aloha/resolve/main/'
def fetch(rel):
    from urllib.parse import quote
    dst=cache/rel
    if dst.is_file():return str(dst)
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix('.download')
    cmd=['curl','-fLsS','--max-filesize','100000000','--max-time','55','--retry','1',mirror+quote(str(rel)), '-o',str(tmp)]
    code=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode
    if code==0 and tmp.is_file() and tmp.read_bytes()[:8] in [b'PXR-USDC',b'#usda 1.']:
        tmp.replace(dst);return str(dst)
    tmp.unlink(missing_ok=True)
    return None
import sys
for folder in sorted((base/'matched_rigid').iterdir()):
    if sys.argv[1:] and folder.name not in sys.argv[1:]:continue
    d=folder/'dependencies.json'
    if not d.exists():continue
    dep=json.loads(d.read_text());info=json.loads((folder/'scene.json').read_text())
    scene=Path(dep['scene']).parent.name
    wants={}
    for key in dep['missing']:wants[key]=Path(scene)/key
    for key,rel in info['missing'].items():wants[key]=Path(*Path(rel).parts[2:])
    with ThreadPoolExecutor(6) as pool: hits=dict(zip(wants,pool.map(fetch,wants.values())))
    dep['downloaded']={k:v for k,v in hits.items() if v}
    dep['unresolved']=[k for k,v in hits.items() if not v]
    (folder/'fetch.json').write_text(json.dumps(dep,indent=2));print(folder.name,'resolved',len(dep['downloaded']),'remaining',dep['unresolved'],flush=True)

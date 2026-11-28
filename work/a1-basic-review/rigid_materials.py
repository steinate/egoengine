"""Restore the original color maps on added task props and sample the tabletop appearance."""
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import subprocess,io,json,os
from PIL import Image
from pxr import Usd,Sdf
import numpy as np
base=Path(__file__).resolve().parent
src=base/'matched_rigid'
ff=base.parent.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg'
import sys
for folder in sorted(src.iterdir()):
    if sys.argv[1:] and folder.name not in sys.argv[1:]:continue
    dest=base/folder.name
    if not (dest/'retarget.json').exists():continue
    d=json.loads((folder/'scene.json').read_text());r=json.loads((dest/'retarget.json').read_text());fetch=json.loads((folder/'fetch.json').read_text())
    wanted={}
    for key,a in d['layout'].items():
        if not a.get('path') or key not in r['paths']:continue
        file=d['resolved'].get(key) or fetch['downloaded'].get(key)
        if not file:continue
        us=Usd.Stage.Open(file);root=us.GetDefaultPrim()
        rel=Path(*Path(a['path']).parts[2:])
        for p in Usd.PrimRange(root):
            for attr in p.GetAttributes():
                if attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
                v=attr.Get()
                if not v or not v.path.lower().endswith(('.png','.jpg','.jpeg','.webp','.tif')):continue
                prop=r['paths'][key]+str(attr.GetPath())[len(str(root.GetPath())):]
                if v.resolvedPath:wanted[prop]=(None,v.resolvedPath);continue
                remote=os.path.normpath(str(rel.parent/v.path))
                if remote.startswith('../') or remote.startswith('/'):continue
                path=base/'genmanip-assets'/remote
                wanted[prop]=(remote,str(path))
    def get(item):
        attr,(remote,path)=item;file=Path(path)
        if remote is None or file.exists():return attr,path
        file.parent.mkdir(exist_ok=True,parents=True)
        tmp=file.with_suffix('.'+str(abs(hash(attr)))+'.new')
        result=subprocess.run(['curl','-fsSL','--max-filesize','12500000','--max-time','25','--retry','1','https://hf-mirror.com/datasets/Axi404/GenManip-Assets-IROS_Aloha/resolve/main/'+quote(remote),'-o',str(tmp)],stderr=subprocess.DEVNULL)
        if result.returncode==0:
            try:
                with Image.open(tmp) as im:im.verify()
                tmp.replace(file);return attr,path
            except (OSError,ValueError):pass
        tmp.unlink(missing_ok=True);return attr,None
    with ThreadPoolExecutor(8) as pool:textures=dict(pool.map(get,wanted.items()))
    img=Image.open(io.BytesIO(subprocess.check_output([ff,'-v','error','-i',r['robot'],'-frames:v','1','-f','mjpeg','-']))).convert('RGB')
    im=np.asarray(img.resize((96,54))).astype(float)/255.
    # Sample the inner tabletop, excluding the backdrop and robot near the image edges.
    sample=im[15:31,32:66].reshape(-1,3);c=np.median(sample,axis=0)
    rgb=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    (dest/'looks.json').write_text(json.dumps(dict(table_color=np.clip(rgb*.75,.02,.65).tolist(),textures={k:v for k,v in textures.items() if v},unresolved=[k for k,v in textures.items() if not v]),indent=2))
    print(folder.name,'restored',sum(bool(v) for v in textures.values()),'missing',sum(not v for v in textures.values()),'table',c,flush=True)

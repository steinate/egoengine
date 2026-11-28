"""Join a language-update Parquet representative to the production episode and its head images."""
import sys,json,hashlib,io,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pyarrow.parquet as pq,lmdb
from PIL import Image
base=Path(__file__).resolve().parent;run=base.parent
exec((run/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
cols=[f'{kind}.{side}_{part}.position' for kind in ['states','actions'] for side in ['left','right'] for part in ['joint','gripper']]
def match(t,branch):
    source=run/'a1-coverage/release-samples/basic_tasks'/t
    tables={}
    for p in sorted(source.glob('*.parquet')):
        t0=pq.read_table(p,columns=cols+['timestamp','frame_index']).to_pydict();tables.setdefault(len(t0['timestamp']),[]).append((p,t0))
    for home in ['SimBox/Lift2','lift2/iros']:
        rd=Path('/manip-oss/genmanip/demonstrations')/home/branch/'render'
        def scan(path):
            try:
                m=Safe(open(path/'meta_info.pkl','rb')).load()
                options=tables.get(m['num_steps'],[])
                if not options:return
                with lmdb.open(str(path/'lmdb'),readonly=True,lock=False,create=False,readahead=False) as env,env.begin() as tx:
                    def val(k):return Safe(io.BytesIO(tx.get(k.encode()))).load()
                    for p,tab in options:
                        if all(np.array_equal(np.asarray(val(k),'f4').ravel(),np.asarray(tab[k],'f4').ravel()) for k in cols):
                            return path,p,tab
            except (OSError,ValueError,TypeError,KeyError):pass
        files=sorted(rd.iterdir())
        result=None
        for at in range(0,len(files),80):
            with ThreadPoolExecutor(10) as ex: candidates=list(ex.map(scan,files[at:at+80]))
            result=next((x for x in candidates if x),None)
            if result:break
        if result:break
    if not result:print(t,'could not match the two available release samples',flush=True);return
    path,p,tab=result;n=len(tab['frame_index'])
    dest=base/'matched_rigid'/t;dest.mkdir(exist_ok=True,parents=True)
    with lmdb.open(str(path/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        keys=[k.decode() for k in tx.cursor().iternext(keys=True,values=False)]
        states={k:np.asarray(Safe(io.BytesIO(tx.get(k.encode()))).load()) for k in keys if '/obj_pose/' in k}
        pic=sorted(k for k in keys if k.startswith('images.rgb.head/'))
        if len(pic)!=n:raise ValueError((len(pic),n))
        ff=run.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg';out=dest/'robot.mp4'
        proc=subprocess.Popen([str(ff),'-v','error','-y','-f','image2pipe','-framerate','30','-i','-','-vf','scale=640:360','-an','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','18',str(out)],stdin=subprocess.PIPE)
        for key in pic:
            buf=tx.get(key.encode())
            if not buf.startswith((b'\xff\xd8',b'\x89PNG')):
                ob=Safe(io.BytesIO(buf)).load();buf=ob if isinstance(ob,bytes) else np.asarray(ob).tobytes()
            if not buf.startswith((b'\xff\xd8',b'\x89PNG')):raise ValueError('unrecognized frame encoding')
            proc.stdin.write(buf)
        proc.stdin.close();assert proc.wait()==0
    np.savez_compressed(dest/'trajectory.npz',**{k:np.asarray(tab[k]) for k in cols},**states,frame_index=tab['frame_index'],timestamp=tab['timestamp'])
    rep=dict(episode=int(p.stem.split('_')[-1]),parquet=str(p),raw=str(path),frames=n,objects=[s for s in states if s.endswith('/position')],fields=list(states),arm_fields_equal=cols,production_robot=str(out),archive=json.load(open(source/'index.json'))['archive'])
    (dest/'source.json').write_text(json.dumps(rep,indent=2));print(t,n,p,path,flush=True)
match(*sys.argv[1:])

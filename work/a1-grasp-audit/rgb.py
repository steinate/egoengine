from pathlib import Path
import json,subprocess,numpy as np
r=Path.home()/'Documents/Codex/artifacts';root=r/'a1-grasp-audit'
def intervals(mask,ids):
 ix=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [[int(ids[a]),int(ids[b-1])] for a,b in zip(ix[::2],ix[1::2]) if b-a>=6]
for kfile in (root/'result').glob('*.json'):
 row=json.loads(kfile.read_text());key=row['key'];signals=np.load(kfile.with_suffix('.npz'));res=[]
 for e in row['events']:
    j=str(e['idx']);b=e['b'];ids=np.arange(max(0,b-30),e['end']);uv=signals[j+'uv'];ok=signals[j+'ok'];arm=signals[j+'arm']
    # Conservative out-of-frame diagnosis with a 12-pixel margin around distal centres.
    off=((uv[:,:,0]<-12)|(uv[:,:,0]>652)|(uv[:,:,1]<-12)|(uv[:,:,1]>372))
    outside=intervals((ids>=b)&off.all(1)&~ok.any(1),ids);match=[]
    if e['arc']:
        proc=subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(r/'a1-three-view-review/videos'/(key+'.mp4')),'-vf',f"select='between(n,{ids[0]},{ids[-1]})',crop=640:360:640:0,scale=320:180",'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],check=True,stdout=subprocess.PIPE)
        pix=np.frombuffer(proc.stdout,np.uint8).reshape(len(ids),180,320,3)
        u=(uv[:,:,0]/2).astype(int).clip(1,318);v=(uv[:,:,1]/2).astype(int).clip(1,178)
        region=np.median(np.stack([pix[np.arange(len(ids))[:,None],v+dy,u+dx] for dx in (-1,0,1) for dy in (-1,0,1)]),axis=0)
        R,G,B=region.transpose(2,0,1);blue=(B>R*1.12+3)&(B>G*1.05+3)
        match=intervals((ids>=b)&ok.any(1)&((blue&ok&arm).sum(1)>=.8*ok.sum(1)),ids)
    res.append(dict(outside=outside,sleeve=match))
 (root/'rgb').mkdir(exist_ok=True);(root/'rgb'/kfile.name).write_text(json.dumps(res))

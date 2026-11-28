"""Check both renderer receipts, measure visible contact from RGB, and compose the synchronized review."""
import hashlib,json,sys,subprocess,io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
base=Path.home()/'Documents/Codex/artifacts';cache=base/'a1-contact-refit-review';orig=base/'a1-three-view-review';audit=base/'a1-grasp-audit'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'a1-three-view-review'));import compose
rows={r['key']:r for r in json.loads((orig/'entries.json').read_text())}
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frames(path,ids,width=None):
    vf="select='"+'+'.join(f'eq(n,{f})' for f in ids)+"'"+(',scale='+str(width)+':-1' if width else '')
    data=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(path),'-vf',vf,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'])
    h=int((width or 1920)*360/1920);return np.frombuffer(data,np.uint8).reshape(len(ids),h,width or 1920,3)
def stable(mask,ix):
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [[int(ix[a]),int(ix[b-1])] for a,b in zip(edge[::2],edge[1::2]) if b-a>=6]
def rgbcheck(d,k,row,clip):
    ev=read(d/'result'/(k+'.json'))['events'];saved=np.load(d/'result'/(k+'.npz'));vis=[]
    for j,e in enumerate(ev):
        tag=str(j);uv=saved[tag+'uv'];ok=saved[tag+'ok'];arm=saved[tag+'arm'];ix=np.arange(max(0,e['b']-30),e['end']);off=((uv[:,:,0]<-12)|(uv[:,:,0]>652)|(uv[:,:,1]<-12)|(uv[:,:,1]>372))
        missing=stable((ix>=e['b'])&off.all(1)&~ok.any(1),ix);sleeve=[]
        if e['arc']:
            stream=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(clip),'-vf',f"select='between(n,{ix[0]},{ix[-1]})',crop=640:360:640:0,scale=320:180",'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'])
            a=np.frombuffer(stream,np.uint8).reshape(len(ix),180,320,3);u=(uv[:,:,0]/2).astype(int).clip(1,318);v=(uv[:,:,1]/2).astype(int).clip(1,178);p=np.median(np.stack([a[np.arange(len(ix))[:,None],v+dy,u+dx] for dx in [-1,0,1] for dy in [-1,0,1]]),axis=0)
            R,G,B=p.transpose(2,0,1);blue=(B>R*1.12+3)&(B>G*1.05+3);sleeve=stable((ix>=e['b'])&ok.any(1)&((blue&ok&arm).sum(1)>=.8*ok.sum(1)),ix)
        vis.append(dict(outside=missing,sleeve=sleeve))
    return vis
def make(pair):
 d,f=pair;k=f.stem;row=rows[k];dr=d/'smooth'/k;out=d/'review'/k;out.mkdir(parents=True,exist_ok=True)
 if (out/'checked.json').exists():
    if not (d/'rgb'/(k+'.json')).exists():
        (d/'rgb').mkdir(exist_ok=True);(d/'rgb'/(k+'.json')).write_text(json.dumps(rgbcheck(d,k,row,out/'triplet.mp4')))
    return
 cfg=read(dr/'config.json');n=row['frames'];ms=cfg['motion']['sha256']
 if sha(dr/'worker.npz')!=ms:raise ValueError('Worker hash '+k)
 for v in [row['recorded_view'],'front']:
    info=cfg['views'][v];origv=row['config']['views'][v];p=dr/v
    if not (p/'pair.mp4').exists():return
    rr=read(p/'render.json');assert rr['inputs']==[ms,origv['camera_sha256'],origv['stage_sha256'],origv['robot_sha256']]
    assert rr['frames']==n and rr['max_pts_error_s']<.001 and rr['max_camera_matrix_error']<1e-7
    assert rr['output_sha256']==sha(p/'pair.mp4') and sha(p/'extrinsics.npz')==origv['camera_sha256']
    info.update(frames=n,video_sha256=rr['output_sha256'])
    compose.probe(p/'pair.mp4',n,1280)
 v=row['recorded_view'];mp4=out/'triplet.mp4'
 subprocess.run(['ffmpeg','-y','-v','error','-threads','2','-i',str(dr/v/'pair.mp4'),'-threads','2','-i',str(dr/'front/pair.mp4'),'-filter_complex_threads','1','-filter_complex','[1:v]crop=640:360:640:0[f];[0:v][f]hstack,setsar=1[v]','-map','[v]','-an','-fps_mode','passthrough','-c:v','libx264','-threads','2','-crf','16','-preset','veryfast','-g','30','-movflags','+faststart',str(mp4)],check=True)
 compose.probe(mp4,n,1920);score=read(f);cues=read(d/'result'/(k+'.json'))['events']
 ids={0,n-1};old=read(audit/'result'/(k+'.json'))['events'];on=read(audit/'onsets'/(k+'.json'))
 for ev in old:
    j=ev['idx'];ids.update([ev['b'],(ev['b']+ev['end'])//2]);ranges=ev['penetr'] or ev['elbow'] or ev['out']
    if ranges:ids.add((ranges[0][0]+ranges[0][1])//2)
    for a,b in on[j]['early']:ids.add(a)
 if k=='pick_the_package_on_conveyor':ids.update([325,406])
 ids=sorted(ids);before=frames(orig/'videos'/(k+'.mp4'),ids,960);after=frames(mp4,ids,960)
 delta=np.abs(after.astype(float)-before);robot=float(np.mean(delta[:,:,:320]));change=delta[:,:,320:].mean(axis=(1,2,3))
 rgb=rgbcheck(d,k,row,mp4);before_rgb=read(audit/'rgb'/(k+'.json'))
 def number(report,label):return sum(b-a+1 for e in report for a,b in e[label])
 (d/'rgb').mkdir(exist_ok=True);(d/'rgb'/(k+'.json')).write_text(json.dumps(rgb))
 screen={'old':{t:number(before_rgb,t) for t in ('sleeve','outside')},'new':{t:number(rgb,t) for t in ('sleeve','outside')}}
 reject=[]
 for tag in ['sleeve','outside']:
    v0,v1=screen['old'][tag],screen['new'][tag]
    if v1>v0+max(5,.05*v0):reject.append('袖子挡手' if tag=='sleeve' else '操作出画')
 if robot>3:reject.append('机械臂参照画面变化')
 if np.max(change)<.015:reject.append('人体画面没有可测变化')
 for block in [after[:,:,320:640],after[:,:,640:]]:
    if np.min(np.std(block,axis=(1,2,3)))<5:reject.append('空白画面')
 sheet=Image.new('RGB',(960,205*len(ids)),(244,244,242));draw=ImageDraw.Draw(sheet)
 for i,fid in enumerate(ids):
    y=i*205;draw.text((5,y+4),f'{k}   F{fid}   left: base / right: refit',fill='black')
    for j,img in enumerate([before[i,:,320:],after[i,:,320:]]):sheet.paste(Image.fromarray(img).resize((480,135)),(j*480,y+28))
 sheet.save(out/'review.jpg',quality=85)
 cfg['refit']['rendered_video_sha256']=sha(mp4);cfg['refit']['rgb']=screen
 for key in ('hold_measurements','contact_tests','recompute_command','replay_commands','measurement_scope','ik'):
    if key in cfg:cfg.setdefault('source_recipe',{})[key]=cfg.pop(key)
 cfg['refit']['geometric_validation']=score;cfg['motion']['file']='worker.npz'
 cfg['replay_commands']=['bash run_env41.sh "$PWD/a1-camera-release/render.py" "$PWD/'+d.name+'/smooth/'+k+'/'+v+'" "$PWD/'+d.name+'/smooth/'+k+'/front"']
 (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=1))
 (out/'checked.json').write_text(json.dumps(dict(key=k,frames=n,hash=sha(mp4),sample_frames=ids,rgb=screen,robot_mae=robot,human_changes=np.round(change,3).tolist(),rejections=reject,version=d.name),ensure_ascii=False))
if __name__=='__main__':
 jobs=[(d,f) for d in cache.glob('a1-contact-refit*') for f in (d/'scores').glob('*.json') if not read(f)['rejections']]
 with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(make,jobs))
 print('三视角成片核验',len(list(cache.glob('*/review/*/checked.json'))),flush=True)

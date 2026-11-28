"""Display the exact pixels around the active fingertips in each synchronized view."""
from pathlib import Path
import io,json,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw
from report import A,B,plan
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-slender-grip'))
from audit import Skin,fk
prior=dict(np.load(A/'a1-renderpeople-sample/prior.npz'))
skins={s:Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),prior,s) for s in 'LR'}
def detail(d):
    out=d/'contact-detail.jpg'
    if out.exists():return
    k=d.name;r=plan[k];z=np.load(d/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform'])
    paper=Image.new('RGB',(900,2*len(r['events'])*143),'white');draw=ImageDraw.Draw(paper)
    for j,ev in enumerate(r['events']):
        e=ev['window'];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();sk=skins[s]
        for vi,view in enumerate((r['view'],'front')):
            cp=np.load(d/view/'extrinsics.npz');T=np.broadcast_to(np.linalg.inv(cp['T_world_from_camera_usd']),(len(g),4,4));K=np.broadcast_to(cp['K_fx_fy_cx_cy'],(len(g),4))
            for ii,f in enumerate([min(a+1,b-1),(a+b)//2,b-1]):
                pts=sk.points(g[f])[np.concatenate(sk.tip)]*.001@T[f,:3,:3].T+T[f,:3,3];zz=-pts[:,2];uv=pts[:,:2]/np.where(abs(zz)<.001,.001,zz)[:,None]*K[f,:2]*[1,-1]+K[f,2:]
                valid=(zz>.012)&(uv[:,0]>=0)&(uv[:,0]<640)&(uv[:,1]>=0)&(uv[:,1]<360)
                size=np.ptp(uv[valid],axis=0) if valid.any() else [180,110];width=int(np.clip(max(size[0]*2,size[1]*3),90,280));height=width*115//300
                cen=uv[valid].mean(0) if valid.any() else [320,180]
                l=int(np.clip(cen[0]-width//2,0,640-width));t=int(np.clip(cen[1]-height//2,0,360-height))
                vf=f'crop={width}:{height}:{640+l}:{t},scale=300:115' if valid.any() else 'crop=640:360:640:0,scale=300:115'
                cmd=['ffmpeg','-v','error','-ss',str(f/30),'-i',str(d/view/'pair.mp4'),'-frames:v','1','-vf',vf,'-c:v','mjpeg','-f','image2pipe','-']
                pic=Image.open(io.BytesIO(subprocess.check_output(cmd)));x=300*ii;y=(2*j+vi)*143
                paper.paste(pic,(x,y));draw.text((x+3,y+117),f'{view}  {s}  frame {f}   tips in frame {valid.mean():.0%}',fill='black')
    paper.save(out,quality=92)
if __name__=='__main__':
    for p in B.glob('media/*/*/triplet.mp4'):detail(p.parent)

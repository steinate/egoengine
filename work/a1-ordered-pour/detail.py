"""Extract original-camera pixels at three phases for close inspection of the selected motion."""
from pathlib import Path
import json,subprocess,sys,io
import numpy as np
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'a1-slender-grip'))
from audit import fk,Skin
A=Path.home()/'Documents/Codex/artifacts';BASE=A/'a1-ordered-pour';prior=dict(np.load(A/'a1-renderpeople-sample/prior.npz'))
def run(d):
    cfg=json.loads((d/'config.json').read_text());s=cfg['side'];w=np.load(d/'worker.npz');g=fk(w['local'],prior['parents'],w['world_transform']);sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
    skin=np.stack([sk.points(q)[np.concatenate(sk.tip)]*.001 for q in g]);b,e=cfg['start'],cfg['end_exclusive'];paper=Image.new('RGB',(810,320),'white');draw=ImageDraw.Draw(paper);samples={}
    for i,view in enumerate(['tasks','front']):
        cp=np.load(d/view/'extrinsics.npz');T=np.linalg.inv(cp['T_world_from_camera_usd']);K=cp['K_fx_fy_cx_cy'];K=np.broadcast_to(K,(len(g),4));T=np.broadcast_to(T,(len(g),4,4));p=skin@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3];z=-p[:,:,2];uv=np.stack([K[:,0,None]*p[:,:,0]/z+K[:,2,None],K[:,3,None]-K[:,1,None]*p[:,:,1]/z],2)
        inside=(z>.02)&(uv[:,:,0]>=4)&(uv[:,:,0]<636)&(uv[:,:,1]>=4)&(uv[:,:,1]<356);samples[view]=[]
        for j,(first,last) in enumerate([(b,b+(e-b)//3),(b+(e-b)//3,b+2*(e-b)//3),(b+2*(e-b)//3,e)]):
            visibility=inside[first:last].mean(1);u=uv[first:last].mean(1);f=first+int((visibility+.0001*np.minimum.reduce([u[:,0],640-u[:,0],u[:,1],360-u[:,1]] )).argmax());u=uv[f].mean(0)
            raw=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(d/view/'pair.mp4'),'-vf',f"select=eq(n\\,{f}),crop=640:360:640:0",'-frames:v','1','-f','image2pipe','-c:v','png','-']);im=Image.open(io.BytesIO(raw))
            # Show enough context for the handle while retaining the original frame's edges.
            box=np.ptp(uv[f],axis=0);width=int(np.clip(max(box[0]*1.8,box[1]*2.5),72,240));height=int(width*140/270);left=int(np.clip(u[0]-width/2,0,640-width));top=int(np.clip(u[1]-height/2,0,360-height));crop=im.crop((left,top,left+width,top+height)).resize((270,140),Image.Resampling.LANCZOS);paper.paste(crop,(270*j,i*160));draw.text((270*j+6,i*160+141),f"{view}   frame {f}   {f/30:.1f}s",fill='black');samples[view].append(f)
    paper.save(d/'grip.jpg',quality=90);(d/'detail.json').write_text(json.dumps(samples))
if __name__=='__main__':
    for k in sys.argv[1:]:run(BASE/k)

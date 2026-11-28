"""Check the far cloth outline at three source frames against both recorded and rendered RGB."""
from cloth_verify import *
from PIL import Image,ImageDraw
import io,subprocess
def outline(k,media,frame,points):
 c=Fold(k);z=np.load(ROOT/(k+'.npz'));cal=np.load(c.p/'tasks/extrinsics.npz');T=cal['T_camera_cv_from_world'][frame];fx,fy,cx,cy=cal['K_fx_fy_cx_cy'][frame]
 xyz=points@T[:3,:3].T+T[:3,3];uv=(xyz[:,:2]/xyz[:,2:])*[fx,fy]+[cx,cy]
 mask=Image.new('L',(640,360));pen=ImageDraw.Draw(mask)
 for tri in uv[z['faces']]:pen.polygon([tuple(x) for x in tri],fill=255)
 mm=np.asarray(mask)>0;im=np.array(Image.open(io.BytesIO(subprocess.check_output(['ffmpeg','-v','error','-ss',str(frame/30),'-i',str(media),'-frames:v','1','-f','image2pipe','-vcodec','png','pipe:1'])))).astype(float)
 out={}
 for j,label in enumerate(['record','official']):
    rgb=im[:,640*j:640*(j+1),:3];xx=np.flatnonzero(mm.any(0));x0,x1=np.quantile(xx,[.20,.8]);dx=[]
    for x in range(int(x0),int(x1),3):
        y=mm[:,x].argmax()
        if y<15 or y>340:continue
        a=rgb[y-10:y+11,x];outside=a[:3].mean(0);inside=a[-3:].mean(0);dr=inside-outside
        if np.linalg.norm(dr)<18:continue
        # Use the first upward 50% crossing between background and the textile.
        v=(a-outside)@dr/(dr@dr);ix=np.flatnonzero((v[:-1]<.5)&(v[1:]>=.5))
        if len(ix)!=1:continue
        i=ix[0];dx.append(i+(.5-v[i])/(v[i+1]-v[i])-10)
    if not dx:
        out[label]=dict(columns=0);continue
    out[label]=dict(columns=len(dx),median_abs_vertical_error_px=round(float(np.median(np.abs(dx))),2),p90_abs_vertical_error_px=round(float(np.percentile(np.abs(dx),90)),2))
 return out
if __name__=='__main__':
 for k in sys.argv[1:]:
    c=Fold(k);v=c.o/'rendered/videos'/(k+'.mp4');z=np.load(ROOT/(k+'-silhouette.npz'));q={str(n):outline(k,v if v.is_file() else dest/'review/videos'/(k+'.mp4'),int(n),pts) for n,pts in zip(z['frames'],z['points'])};print(k,q);(c.o/'outline-check.json').write_text(json.dumps(q))

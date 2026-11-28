"""Check luminance and decoded movement on the rendered half independently of the robot footage."""
from prepare import A
import json,hashlib,subprocess,sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def check(p):
    key=p.stem;h=hashlib.sha256(p.read_bytes()).hexdigest();out=A/'review/decoded'/(key+'.json')
    if out.exists() and json.loads(out.read_bytes())['sha256']==h:return
    raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(p),'-vf','scale=192:36','-threads','1','-f','rawvideo','-pix_fmt','gray','pipe:1']);v=np.frombuffer(raw,np.uint8).reshape(-1,36,192)
    result={}
    for j,name in enumerate(['record','worker','front']):
        pix=v[:,:,j*64:(j+1)*64].astype(float);mu=pix.mean((1,2));sigma=pix.std((1,2));delta=np.abs(pix[1:]-pix[:-1]).mean((1,2))
        result[name]=dict(black_frames=int((mu<2).sum()),blank_frames=int((sigma<1).sum()),mean_range=[round(float(mu.min()),2),round(float(mu.max()),2)],max_frame_change=round(float(delta.max()),2))
    out.write_text(json.dumps(dict(sha256=h,frames=len(v),panels=result)))
if __name__=='__main__':
    (A/'review/decoded').mkdir(exist_ok=True);paths=list((A/'review/videos').glob('*.mp4'));paths=[p for p in paths if not p.name.endswith('.work.mp4')]
    with ThreadPoolExecutor(3) as pool:list(pool.map(check,paths))

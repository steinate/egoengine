"""Measure horizontal sleeve motion at a fixed band of rows in the actual ego frames."""
from pathlib import Path
import numpy as np,subprocess,json,sys
def measure(video):
    start,end=326,409
    vf=f"select='between(n,{start},{end})',crop=640:360:640:0"
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',video,'-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(raw,np.uint8).reshape(-1,360,640,3)
    assert len(frames)==end-start+1
    pos=[]
    for frame in frames:
        band=frame[278:299,40:600].astype(float);red,green,blue=band.transpose(2,0,1)
        mask=(blue>green*1.13)&(blue>red*1.02)&(blue>30)
        y,x=np.where(mask)
        pos.append(float(np.mean(x)+40) if len(x)>40 else np.nan)
    out={}
    for label,a,b in [('approach',330,345),('contact',350,365),('lift',385,405)]:
        valid=np.array(pos)[a-start:b-start+1];good=int(np.isfinite(valid).sum())
        dv=np.diff(valid);excess=np.nansum(abs(dv))-abs(valid[-1]-valid[0]);out[label]=dict(reversal_extra_px=round(float(excess),2),tracked_frames=good,total=len(valid),peak_horizontal_step_px=round(float(np.nanmax(abs(np.diff(valid)))),2) if good>=2 else None,peak_horizontal_accel_px=round(float(np.nanmax(abs(np.diff(valid,n=2)))),2) if good>=3 else None)
    return out
if __name__=='__main__':print(json.dumps(measure(sys.argv[1])))

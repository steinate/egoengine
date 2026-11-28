"""Decode both panels, compare PTS to the source clock, and flag failed/blank frontal captures."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np

def check(path):
    receipt=json.loads((path/'render.json').read_bytes())
    output=path/'pair.mp4'
    key=hashlib.sha256(output.read_bytes()).hexdigest()
    assert key==receipt['output_sha256']
    dest=path/'video-check.json'
    if dest.exists() and json.loads(dest.read_text())['sha256']==key:return
    result=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:frame=best_effort_timestamp_time','-of','json',output]))
    pts=np.array([float(frame['best_effort_timestamp_time']) for frame in result['frames']])
    with np.load(path/'extrinsics.npz') as z:t=z['timestamp_s']
    assert result['streams'][0]=={'width':1280,'height':360}
    assert len(pts)==len(t)==receipt['frames'] and np.max(np.abs(pts-(t-t[0])))<.001
    pixels=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-threads','2','-i',output,'-vf','crop=640:360:640:0,scale=128:72','-threads','1','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(pixels,'u1').reshape(len(t),72,128,3)
    min_std=float(frames.std(axis=(1,2,3)).min())
    # The head/torso region should retain the native blue Worker clothing throughout.
    torso=frames[:,:52,18:110,:].astype('f4')
    r,g,b=torso.transpose(3,0,1,2)
    jacket=(b>r*1.15)&(b>g*1.06)&(b>43)&(r<175)
    present=float(jacket.mean(axis=(1,2)).min())
    change=float(np.abs(frames.astype('f4')-frames[0]).mean(axis=(1,2,3)).max())
    if min_std<6 or change<.15 or present<.006:
        raise ValueError((path.name,min_std,change,present))
    dest.write_text(json.dumps(dict(sha256=key,frames=len(t),pts_error_s=float(np.max(np.abs(pts-(t-t[0])))),min_frame_std=min_std,peak_mean_rgb_change=change,min_blue_torso_fraction=present),indent=1))
if __name__=="__main__":
    for d in sorted(Path(sys.argv[1]).iterdir()):
        if (d/'render.json').exists():check(d)

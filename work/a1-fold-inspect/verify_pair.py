"""Compare the complete fold rerenders with the published inputs before promotion."""
import json,sys,hashlib,subprocess
from pathlib import Path
import numpy as np
base=Path.home()/'Documents/Codex/artifacts';release=base/'a1-grasp-side/release';fresh=base/'a1-fold-release/tasks'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for k in ('fold_short_shirts','fold_short_pants'):
    p=fresh/k;old=release/'review/tasks'/k;v=load(p/'render.json');q=load(p/'visibility.json');m=load(p/'input.json');raw=load(old/'render.json')
    assert v['inputs']==raw['inputs'] and sha(p/'extrinsics.npz')==v['inputs'][1] and v['output_sha256']==sha(p/'pair.mp4')
    assert v['ego_mesh']=='left_forearm' and v['cloth_points_sha256']==q['cloth_points_sha256'] and v['frames']==q['frames']==raw['frames']==1200 and v['max_camera_matrix_error']==0 and v['max_pts_error_s']<.001
    def video(path):
        js=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height:frame=best_effort_timestamp_time','-of','json',str(path)]))
        assert js['streams'][0]['width']==1280 and js['streams'][0]['height']==360
        return np.array([float(f['best_effort_timestamp_time']) for f in js['frames']])
    np.testing.assert_array_equal(video(old/'pair.mp4'),video(p/'pair.mp4'))
    assert q['proximal_on_hand_frames']==0
    z=np.load(p/'visibility.npz')['pixels'];bad=np.where((z[:,0]>0)&(z[:,1]==0))[0]
    print(k,q['frames'],'frames; in-frame fully hidden:', len(bad),'out-of-frame:',len(q['hand_outside']),'targeted proximal occlusions:',q['proximal_on_hand_frames'])

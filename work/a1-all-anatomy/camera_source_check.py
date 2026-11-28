"""Verify source-calibration arrays, optical axes and actual render receipts before release."""
import hashlib,json
from pathlib import Path
import numpy as np
from prepare import A
from collections import Counter
def audit():
    source=json.loads((A/'fold-review/source-camera.json').read_text())
    report={}
    for row in json.loads((A/'index.json').read_text()):
        k=row['key'];mode=row['recorded_view'];p=A/k/mode
        q=source[k];z=np.load(p/'extrinsics.npz');r=json.loads((A/'review'/k/mode/'render.json').read_text())
        for name in ('frame_index','timestamp_s','T_world_from_camera_cv','T_world_from_camera_usd','T_camera_cv_from_world','K_fx_fy_cx_cy'):
            digest=hashlib.sha256(np.ascontiguousarray(z[name],dtype='<f8').tobytes()).hexdigest()
            if digest!=q['digests'][name]:raise ValueError((k,name))
        assert np.array_equal(z['frame_index'],np.arange(row['frames']))
        assert np.max(abs(z['T_world_from_camera_cv']@np.diag([1,-1,-1,1])-z['T_world_from_camera_usd']))<1e-6
        assert np.max(abs(z['T_camera_cv_from_world']@z['T_world_from_camera_cv']-np.eye(4)))<1e-6
        assert r['inputs'][1]==hashlib.sha256((p/'extrinsics.npz').read_bytes()).hexdigest() and r['inputs'][2:]==row['inputs'][mode][2:] and r['frames']==row['frames'] and r['max_camera_matrix_error']<1e-6 and r['max_pts_error_s']<.001
        report[k]=dict(frames=r['frames'],source=q['source'],convention=q['convention'],render_matrix_error=r['max_camera_matrix_error'],max_time_error=r['max_pts_error_s'],first_K=z['K_fx_fy_cx_cy'][0].tolist(),first_T_world_from_camera_cv=z['T_world_from_camera_cv'][0].tolist())
    return report
if __name__=='__main__':
    result=audit();(A/'fold-review/camera-audit.json').write_text(json.dumps(result,indent=1));print(len(result),sum(q['frames'] for q in result.values()))

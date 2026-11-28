"""Replace the verified render cache used by subsequent publication jobs."""
import hashlib
import json
import os
from pathlib import Path
import shutil

base=Path(__file__).resolve().parent
for source in base.glob('rotate_*'):
    if not source.is_dir():continue
    info=json.loads((source/'tasks/input.json').read_text())
    variant=Path(info['worker']).parts[-3]
    dest=base.parent/'a1-overnight/media'/variant/source.name
    receipt=json.loads((dest/'verified.json').read_text());hashes=[]
    for view in ('tasks','front'):
        src=source/view
        r=json.loads((src/'render.json').read_text());previous=json.loads((dest/view/'render.json').read_text())
        assert r['inputs']==previous['inputs'] and receipt['worker']==r['inputs'][0]
        assert r['frames']==r['scene_motion']['verified_frames'] and hashlib.sha256((src/'pair.mp4').read_bytes()).hexdigest()==r['output_sha256']
        assert r['scene_motion']['max_world_matrix_error']<1e-6
        hashes.append(r['output_sha256'])
    for view in ('tasks','front'):
        for name in ('pair.mp4','render.json'):
            tmp=dest/view/(name+'.motion.tmp')
            shutil.copyfile(source/view/name,tmp);os.replace(tmp,dest/view/name)
    receipt['rendered_video_sha256']=hashes
    tmp=dest/'verified.motion.tmp';tmp.write_text(json.dumps(receipt));os.replace(tmp,dest/'verified.json')

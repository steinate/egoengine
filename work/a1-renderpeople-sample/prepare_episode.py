"""Create a separate preview run referencing the published episode and new scan pose."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for person in sys.argv[1:]:
 for dr in sorted((root/'preview'/person).iterdir()):
    k=dr.name
    src=root.parent/'a1-camera-release/published'/k
    cfg=json.loads((src/'config.json').read_text())
    view=src/cfg['default_view'];meta=cfg['views'][cfg['default_view']]
    m=meta['input'].copy()
    if sha(Path(m['worker']))!=cfg['motion']['sha256']:raise ValueError('Worker motion mismatch')
    src_cam=view/'extrinsics.npz'
    assert sha(src_cam)==cfg['official_camera_verification']['compared_extrinsics_sha256']
    dst=dr/'extrinsics.npz'
    if not dst.exists():dst.symlink_to(src_cam)
    m.pop('worker_guard',None);m.pop('front_surface',None)
    assets=root/'assets'/person
    fingerprint={n:sha(assets/n) for n in ('rig.npz','diffuse.jpg','roughness.jpg','normal.jpg')}
    m['renderpeople']=dict(name=person,files=fingerprint,pose_sha256=sha(dr/'pose.npz'),renderer_sha256=sha(root/'sample_skin.py'))
    (dr/'input.json').write_text(json.dumps(m,indent=2))

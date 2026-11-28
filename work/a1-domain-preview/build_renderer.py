"""Extend the validated Human Ego replay with seeded stage appearance; the baseline stays usable."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'a1-renderpeople-sample/render.py'
src=base.read_text().replace('import sample_skin','import sample_skin\nimport scene_variation')
src=src.replace("    output=directory/'pair.mp4'",'''    variation=m['domain']
    assert sha(root/'scene_variation.py')==variation['scene_code_sha256'] and sha(Path(__file__))==variation['renderer_sha256']
    assert sha(Path(m['layout'])/'motion.npz')==variation['source_motion_sha256']
    output=directory/'pair.mp4\'''' )
src=src.replace("if receipt.exists() and output.is_file() and", "if receipt.exists() and output.is_file() and read(receipt).get('domain')==variation and")
src=src.replace("    spec=m['renderpeople'];", "    table_meshes=scene_variation.apply(st,variation)\n    spec=m['renderpeople'];")
src=src.replace('    verify_fabric =', '''    objects=[(a,track) for a,track in items if str(a.GetPath()).startswith('/World/oo3d_object')]
    assert len(objects)==2
    object_digests={str(a.GetPath()):hashlib.sha256() for a,_ in objects}
    verify_fabric =''')
src=src.replace('            if verify_fabric:', '''            for attr,track in objects:
                observed=np.asarray(attr.Get()).T
                np.testing.assert_allclose(observed,track[i],rtol=0,atol=1e-7)
                object_digests[str(attr.GetPath())].update(np.ascontiguousarray(observed,dtype='<f8').tobytes())
            if verify_fabric:''')
src=src.replace("write(receipt,dict(key=m['key'],","write(receipt,dict(key=m['key'],domain=variation,table_meshes=table_meshes,object_transform_sha256={k:v.hexdigest() for k,v in object_digests.items()},")
src=src.replace("app=SimulationApp({", """device_options = {}
if 'A1_RENDER_GPU' in os.environ:
    gpu_index = int(os.environ['A1_RENDER_GPU'])
    device_options = {'active_gpu': gpu_index, 'physics_gpu': gpu_index}
app=SimulationApp({**device_options, """)
compile(src,'render.py','exec')
(root/'render.py').write_text(src)

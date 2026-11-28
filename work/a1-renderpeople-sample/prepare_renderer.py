"""Use the exact existing Isaac RGB replay, replacing only the character binding."""
from pathlib import Path
root=Path(__file__).resolve().parent
src=root.parent/'a1-idle-review/render.py'
renderer=src.read_text().replace('from worker_skin import bind_worker','import sample_skin')
begin=renderer.index('    skin=bind_worker(')
end=renderer.index('    # Fixed symmetric USD',begin)
renderer=renderer[:begin]+'''    spec=m['renderpeople'];assets=root/'assets'/spec['name']
    assert all(sha(assets/name)==value for name,value in spec['files'].items())
    assert sha(directory/'pose.npz')==spec['pose_sha256'] and sha(root/'sample_skin.py')==spec['renderer_sha256']
    skin=sample_skin.bind(st,directory,assets,m)
    surface_receipt=lambda:spec
'''+renderer[end:]
renderer=renderer.replace("    if receipt.exists() and output.is_file() and", "    if receipt.exists() and output.is_file() and read(receipt).get('external_surface')==m.get('renderpeople') and")
(root/'render.py').write_text(renderer)

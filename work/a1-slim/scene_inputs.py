from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()
for p in (root/'provenance').glob('*/config.json'):
    v=json.loads(p.read_text());m=json.loads((root.parent/'a1-recorded-camera/tasks'/v['key']/'input.json').read_text())
    inputs=[]
    if m['layout']:
        lay=Path(m['layout']);fit=json.loads((lay/'fit.json').read_text());inputs=[lay/'fit.json',lay/'motion.npz']
        if fit['kind']=='cloth':inputs.append(Path(fit['source']))
        if fit['kind']=='rigid':inputs.append(root.parent/'a1-basic-review'/lay.name/'looks.json')
    else:
        orig=Path(m['original']);inputs=[orig/'scene-check.json'] if (orig/'scene-check.json').exists() else [orig/'objects.npz',orig/'retarget.json']
    v['scene_inputs']=[dict(path=str(f),sha256=digest(f)) for f in inputs];p.write_text(json.dumps(v,ensure_ascii=False))

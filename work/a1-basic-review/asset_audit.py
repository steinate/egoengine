"""Check dependencies of a matched plan using production and sibling asset directories."""
from pathlib import Path
import json,yaml
from pxr import Sdf
base=Path(__file__).resolve().parent
root=Path('/manip-oss/genmanip/assets')
variants=list((root/'scene_usds').glob('IROS*'))
import sys
for folder in (base/'matched_rigid').iterdir():
    if sys.argv[1:] and folder.name not in sys.argv[1:]:continue
    if not (folder/'scene.json').exists():continue
    info=json.loads((folder/'scene.json').read_text())
    cfg=yaml.safe_load(open(info['config']))['demonstration_configs'][0]
    relative=Path(cfg['usd_name']+'.usd')
    options=[root/relative]+[f.joinpath(*relative.parts[2:]) for f in variants]
    source=next((p for p in options if p.is_file()),None)
    if not source:continue
    layer=Sdf.Layer.FindOrOpen(str(source)); resolved={};missing={}
    for ref in layer.GetExternalReferences():
        rel=Path(ref)
        pp=[source.parent/rel,root/rel,root/'object_usds'/rel,root/'object_usds/objaverse_usd'/rel.name,root/'object_usds/objaverse_usd_cooked'/rel.name]
        for alt in variants:
            parent=alt.joinpath(*relative.parts[2:-1]);pp.extend([parent/rel,parent/'objaverse_usd'/rel.name,parent/'Downloads'/rel.name])
        hit=next((p for p in pp if p.is_file()),None)
        if hit:resolved[ref]=str(hit)
        else:missing[ref]=str(pp[1])
    data=dict(scene=str(source),resolved=resolved,missing=missing,missing_instances=info['missing'])
    (folder/'dependencies.json').write_text(json.dumps(data,indent=2))
    print(folder.name,len(resolved),'base dependencies unresolved',list(missing),'instances',list(info['missing']),flush=True)

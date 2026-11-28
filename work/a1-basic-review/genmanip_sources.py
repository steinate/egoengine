"""Resolve original scene, object names and frame-status markers from GenManip plans."""
from pathlib import Path
import json,yaml,numpy as np
base=Path(__file__).resolve().parent
exec((base.parent/'a1-contact-expansion/extract_pair.py').read_text().split('import argparse')[0])
root=Path('/manip-oss/genmanip')
names={'collect_the_shoes':'collect_two_shoes','organize_the_alarm_clocks':'collect_two_alarm_clocks','organize_colorful_cups':'organize_colorful_cups','select_a_drink':'put_drink_on_basket','sort_the_table_waste':'sort_waste','pick_the_priced_item':'purchase_gift_box'}
scene_roots=[x for x in (root/'assets/scene_usds').iterdir() if x.name.startswith('IROS')]
names.update(organize_the_brushes='oil_painting_recognition',organize_the_glues_language='collect_three_glues',organize_the_teaboxes_language='gather_three_teaboxes')
import sys
for task,branch in names.items():
    if sys.argv[1:] and task not in sys.argv[1:]:continue
    if not (base/'matched_rigid'/task/'source.json').exists():continue
    folder=base/'matched_rigid'/task
    r=json.loads((folder/'source.json').read_text());ep=Path(r['raw']).name
    options=[root/'demonstrations'/variant/branch/'trajectory'/ep for variant in ('lift2/iros','SimBox/Lift2')]
    candidate=next((p for p in options if (p/'meta_info.pkl').exists()),None)
    if not candidate:print(task,'no matching plan directory',flush=True);continue
    m=Safe(open(candidate/'meta_info.pkl','rb')).load()
    if 'task_data' not in m:continue
    d=m['task_data']; layout=d['initial_layout']
    raw=np.load(folder/'trajectory.npz')
    resolved={};missing={};fallback={}
    for key,v in layout.items():
        path=v.get('path')
        if not path:continue
        recorded=raw.get('observation/obj_pose/'+key+'/position')
        if recorded is None:continue
        original=root/'assets'/path
        opts=[original]
        parts=Path(path).parts
        if parts[0]=='scene_usds':
            for s in scene_roots:opts.append(s.joinpath(*parts[2:]))
        if original.suffix!='.usd':opts+= [x.with_suffix('.usd') for x in opts]
        found=next((x for x in opts if x.is_file()),None)
        if found:
            resolved[key]=str(found)
            if found!=original:fallback[key]=[path,str(found)]
        else:missing[key]=path
    goals=[g.get('obj1_uid') for g in d['task_path']]
    def tidy(x):
        if isinstance(x,dict):return {str(k):tidy(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [tidy(v) for v in x]
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        return x
    out=dict(config=str(candidate/'config.yaml'),metadata=str(candidate/'meta_info.pkl'),layout=tidy(layout),resolved=resolved,missing=missing,fallback=fallback,task_path=tidy(d['task_path']),frame_status=d['frame_status'],cameras=tidy(d['camera_data']))
    (folder/'scene.json').write_text(json.dumps(out,indent=2))
    print(task,'goals',goals,'resolved',len(resolved),'missing',missing,'rebound',list(fallback),flush=True)

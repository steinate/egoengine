"""Account for the difference between replaying a published pose and fitting an articulated link."""
from pathlib import Path
from hashlib import sha256
import json
here=Path(__file__).resolve().parent
parent=here.parent
load=lambda p:json.loads(p.read_text())
def identifier(p):
    return dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest())
def collect(k,row):
    meta_file=parent/'a1-camera-release/published'/k/row['view']/'input.json'
    m=load(meta_file);original=Path(m['original']);layout=Path(m['layout']) if m.get('layout') else original;root=parent/'a1-articulation'/k
    found={};paths=[meta_file,original/'scene-check.json',original/'episode.json',original/'retarget.json',original/'release-provenance.json',root/'tracking.json',root/'source.json',layout/'fit.json']
    for p in paths:
        if p.is_file():found[p.name]=identifier(p)
    c=load(original/'scene-check.json') if (original/'scene-check.json').exists() else {}
    j=c.get('joint_fit');data=dict(evidence=found,stage=m['stage'],max_object_matrix_error=c.get('object_matrix_max_abs'))
    if isinstance(j,dict):
        mode='关节运动由源画面和机构几何配准估计'
        data.update(joint_method=j.get('method'),selected_cad=j.get('info'),selected_cache=j.get('cache'),joint_unit=j.get('unit'),recovered_travel=j.get('travel'))
    elif (original/'episode.json').exists() and load(original/'episode.json').get('recorded_object_tracks'):
        mode='回放原 episode 记录的物体位姿'
        data['recorded_fields']=load(original/'episode.json')['recorded_object_tracks']
    elif (original/'retarget.json').exists():
        r=load(original/'retarget.json');data['recorded_fields']=r.get('objects',[])
        mode='回放原 episode 记录的物体位姿' if data['recorded_fields'] else '沿用已有重建场景，源物体通道待核实'
    elif (layout/'fit.json').exists() and 'fold' in k:
        p=Path(load(layout/'fit.json')['source']);data['cloth_usd']=str(p);mode='回放布料 USD 的逐帧网格'
    else:mode='沿用已有重建场景，源物体通道待核实'
    data['origin']=mode
    return data
if __name__=='__main__':
    rows={k:collect(k,r) for k,r in load(here/'manifest.json').items()};out=here/'status/source-origin.json'
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rows,ensure_ascii=False));tmp.replace(out)

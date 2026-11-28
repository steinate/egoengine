"""Select the measured candidate and stage its pinned per-task recipe."""
from pathlib import Path
import json,sys,shutil
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def run(k,version):
    src=root/version/'final'/k;dst=root/'production/final'/k;dst.mkdir(exist_ok=True,parents=True)
    for f in src.iterdir():
        if f.is_file():shutil.copy2(f,dst/f.name)
    cfg=read(dst/'pinch.json');qa=read(dst/'verify.json');ck=read(dst/'check.json');a=read(dst/'axes.json')
    assert ck['limits_ok'] and max(x['max_excess_deg'] for x in a['after'].values())<=.1
    plane=read(dst/'clearance.json')['after'];reasons=qa['reasons']
    if plane['shaft_inside_peak_mm']>3 or plane['table_inside_peak_mm']>2:
        reasons.append('shaft penetration')
    pub=read(dst/'publication.json');pub['release']['kinematic_reasons']=reasons;pub['release']['publish']=not(reasons or pub['release']['visibility_reasons'])
    (dst/'publication.json').write_text(json.dumps(pub));(dst/'verify.json').write_text(json.dumps(qa))
    steps=['pinch.py '+k+' pinch']
    # Include the numerical H and finger rotations in pinch.json for direct arm re-solving.
    if 'canonical_hand_to_object' in cfg:steps.append('saved_pose.py '+k+' <task>/pinch.json')
    if cfg.get('post_solver')=='free_roll.py':steps.append('free_roll.py '+k+' fitted refined')
    if 'contact_ik' in cfg:steps.append('contact_ik.py '+k+' fitted refined')
    (dst/'recipe.json').write_text(json.dumps(dict(selected=version,steps=steps,pre_fit_seed='solver-seed.npz',stage_config='pinch.json',frozen_reconstruction='resolve.py',thresholds=dict(distal_skin_gap_mm=3,opposed_fraction=.9,shaft_cross_section_peak_mm=3,table_peak_mm=2)),indent=2))
if __name__=='__main__':run(*sys.argv[1:])

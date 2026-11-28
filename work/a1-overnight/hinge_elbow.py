"""Improve upper limb clearance around verified hinge contact, then retest without the hinge drive."""
from qualification import *
import body_path
from appliance import audit
from appliance_witness import check
from door_pressure import measure
sys.path.insert(0,str(HERE))
from render_queue import render as render_frames
V='overnight_hinge_elbow'
if __name__=='__main__':
    body_path.V=V
    for k in ['close_the_microwave_part2','open_the_microwave_part2','open_the_microwave_part1']:
        base='overnight_door_surface_slide';body_path.solve(k,base);src=worker_path(k,V)
        if not src.is_file():continue
        audit(k,V);check(k,V);q=summarize(k,V);trial=measure(k,V) if k.startswith('close_') else {}
        print(k,trial,q['body'],q['geometry_reasons'],flush=True)
        if not q['geometry_reasons'] and max(q['world_accel_p99'].values())<12 and (not trial or trial['passed']):render_frames(k,V)

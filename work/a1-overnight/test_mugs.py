from qualification import *
from parts import audit_part
from passive_probe import export,rigs
import os
for k,v in [('hang_the_cup_on_rack_left_arm','overnight_patch'),('hang_the_cup_on_rack_right_arm','overnight_trim'),('insert_the_markpen_in_penholder_left_arm','overnight_contact')]:
    audit_part((k,v));q=summarize(k,v);print(k,choose(k),q['geometry_reasons'],q['world_accel_p99'],read(HERE/'parts'/v/(k+'.json'))['events'],flush=True)
    if k in rigs:
        os.environ['GRIP_VARIANT']=v;os.environ['GRIP_OUTPUT']=str(HERE/'passive'/v);export(k,rigs[k])

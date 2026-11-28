import sys
render_specs=sys.argv[1:]
from model import *
from accept import render,check
batch=[]
for pair in render_specs:
    k,v=pair.split(':');cfg=read(folder/v/k/'config.json');qa=cfg['ordered_grasp']
    assert not check(k,v) and qa['opposed_pad_frames']>=.985*qa['frames'] and qa['finger_order_min_mm']>=8
    if 'water' in k:assert qa['palm_and_digit_frames']>=.98*qa['frames'] and qa['new']['heights_mm'][0]<qa['original']['heights_mm'][0] and abs(qa['mean_centre_mm'])<.2*qa['new']['span_mm']
    batch.append((k,v))
render(batch)

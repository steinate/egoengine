"""Locate exact joint-limit failures by side and loaded/unloaded phase before selecting an IK change."""
from qualification import *
from grade import limits
from scipy.spatial.transform import Rotation
def joint_rows(k,v):
    z=np.load(worker_path(k,v));x=z['local'];out=[]
    for s in 'LR':
        active=np.zeros(len(x),bool)
        for e in specs[k]['windows']:
            if e['side'][0].upper()==s:active[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=True
        for j,nm in enumerate(names):
            if not nm.startswith(s+'_') or (nm[2:] not in ('Upperarm','Forearm','Hand','Clavicle') and nm[2:-1] not in DIGITS):continue
            peak=np.rad2deg(Rotation.from_matrix(prior['rest'][j,:3,:3].T@x[:,j,:3,:3]).magnitude())-limits(nm)[0];hit=peak>.1
            if hit.any():out.append(dict(joint=nm,peak=float(peak.max()),active=int((active&hit).sum()),total=int(hit.sum()),frames=spans(hit)))
    return out
if __name__=='__main__':
    for k in ['store_the_toothbrushes_part1','store_the_toothbrushes_part2','organize_the_colorful_cups','open_the_microwave_from_scratch','watering_plants_right_arm','sort_the_rubbish_1l2r','organize_the_glues_language','organize_the_teaboxes_language']:
        v='overnight_girdle_trajectory'
        if worker_path(k,v).exists():print(k,joint_rows(k,v),flush=True)

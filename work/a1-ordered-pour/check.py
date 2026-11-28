import sys
jobs=sys.argv[1:]
from plan import *
from gate import qualify
from accept import check
from frame_visibility import examine
def verify(k):
    c=context_for(k);d=folder/V/k;cfg=read(d/'config.json');z=np.load(d/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform']);b,e=c['b'],c['e'];rows=np.array([sample(c,c['sk'].points(gg[f]),f) for f in range(b,e)]);palm,thumb=rows[:,4],rows[:,5];digit=(rows[:,6:]>0).sum(1);ok=(thumb>0)&(digit>=3);np.savez_compressed(d/'contact.npz',rows=rows)
    review(k,V);qualify(k,V);issues=check(k,V);qa=dict(frames=e-b,opposed_pad_frames=int(ok.sum()),palm_and_digit_frames=int((ok&(palm>0)).sum()),finger_order_min_mm=float(rows[:,:3].min()),mean_centre_mm=float(rows[:,3].mean()),original=summary(c,c['p']),new=summary(c,material(c,c['f'],c['sk'].points(gg[c['f']]))),base_issues=issues)
    print(k,qa,flush=True)
    cfg.update(ordered_grasp=qa,visibility=examine((k,V))[1]);(d/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__':
    for k in jobs:verify(k)

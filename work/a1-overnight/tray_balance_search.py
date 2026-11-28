"""Find bilateral material-frame seat adjustments by simulating both blocks and the free tray."""
from loaded_tray_trial import *
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import qmc
from functools import lru_cache
PATH=ART/'airborne/overnight_loaded_tray/stack_the_boxes_left_right'
@lru_cache(None)
def data():
    pose=np.load(PATH/'1/cargo.npz');mass=json.loads((ART/'asset_mass/stack_the_boxes_left_right.json').read_text())['values'];cargo={}
    for j in (0,2):
        p=PATH/str(j);q=np.load(p/'probe.npz');m=json.loads((p/'meta.json').read_text());cargo['block'+str(j)]=(pose['T'+str(j)],[q[h] for h in q if h.startswith('obj_')],mass[m['object']]['bodies'][0]['mass_kg'])
    z=dict(np.load(PATH/'1/probe.npz'));z.update(mass=np.array(mass['place_object']['bodies'][0]['mass_kg']),initial_object_twist=twist(z['T']));return cargo,z
def case(pair):
    p,mus=pair;cargo,src=data();z=dict(src);T=z['T'];records={};p=np.array(p).reshape(2,3)
    for i,s in enumerate('LR'):
        off=T[:,:3,:3]@(p[i]*.001)
        for name in src:
            if name.startswith('after_pos_'+s+'_'):z[name]=src[name]+off
    for mu in mus:
        payload=Payload(cargo);tray=module.simulate(z,mu=mu,stage='hold',payload=payload);blocks=payload.summary()
        records[str(mu)]=dict(tray=tray,blocks=blocks)
    def loss(r):
        tray=r['tray']; bl=r['blocks'].values();errs=[max(b['max_rotation_error_deg']/20,b['max_position_error_mm']/25,100*max(0,.96-b['support_fraction'])) for b in bl];return max(*errs,tray['peak_normal_per_contact_N']/80,tray['max_carry_error_mm']/25,tray['max_carry_rotation_deg']/20)
    return dict(material_mm=p.tolist(),trials=records,worst=max(loss(r) for r in records.values()))
if __name__=='__main__':
    draws=(qmc.Sobol(6,scramble=True,seed=747).random_base2(7)-.5)*8
    with ProcessPoolExecutor(3) as pool:
        coarse=list(pool.map(case,[(p,[.65]) for p in np.r_[np.zeros((1,6)),draws]],chunksize=3));short=sorted(coarse,key=lambda r:r['worst'])[:15];precise=sorted(pool.map(case,[(r['material_mm'],[.45,.65]) for r in short]),key=lambda r:r['worst'])
    out=PATH/'1/balance-search.json';out.write_text(json.dumps(dict(parent_worker=json.loads((PATH/'1/meta.json').read_text())['worker'],screened=len(coarse),tested=precise)));print(precise[0],flush=True)

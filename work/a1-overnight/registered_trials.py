from special import *
import shutil
from concurrent.futures import ProcessPoolExecutor
def trial(item):
    k,back,lat,gain=item;d=HERE/'regtrials'/k/f'{back:.3f}_{lat:.3f}_{gain:.2f}';d.mkdir(exist_ok=True,parents=True)
    try:task(k,back,lat,gain,d);return str(d)
    except Exception:(d/'last-error').write_text(traceback.format_exc())
def best(k):
    out=folder/'overnight_registered'/k;options=[]
    for f in (HERE/'regtrials'/k).glob('*/config.json'):
        cfg=read(f)
        if cfg.get('validated'):options.append((np.hypot(cfg['stance_back_m'],cfg['stance_lateral_m']),abs(cfg['standby_gain']-1),str(f.parent)))
    if options:
        _,_,p=min(options);p=Path(p)
        for name in ['worker.npz','config.json']:shutil.copyfile(p/name,out/name)
        print('Qualified',k,p,flush=True)
if __name__=='__main__':
    jobs=[]
    for k in ('push_the_storagefurniture_left_arm_middle','open_the_microwave_right_arm_part2'):
        for b in (0,.025,.05,.075,.10):
            for lat in (-.035,0,.035):
                jobs.append((k,b,lat,1.55 if k.startswith('push') else 1.))
    with ProcessPoolExecutor(4) as pool:list(pool.map(trial,jobs))
    for k in set(j[0] for j in jobs):best(k)

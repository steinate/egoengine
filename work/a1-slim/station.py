from free_roll import *
import os
def shift(k,version,mm):
    src=ROOT/version/'final'/k;dst=ROOT/('station'+str(mm))/'final'/k;dst.mkdir(parents=True,exist_ok=True)
    cfg=read(src/'pinch.json');base,c,T,pts=geometry(k);tar=np.array(cfg['surface_targets_m']);H=np.array(cfg['canonical_hand_to_object']);y=tar[:,1].mean()
    delta=shaft(pts,y+mm*.001)[0]-shaft(pts,y)[0];H[:3,3]+=delta;cfg.update(canonical_hand_to_object=H.tolist(),surface_targets_m=(tar+delta).tolist(),station_offset_mm=mm,station_source=version)
    if not (dst/'worker.npz').exists():os.link(src/'worker.npz',dst/'worker.npz')
    write(dst/'pinch.json',cfg);solve(k,'station'+str(mm),'placed'+str(mm))
if __name__=='__main__':shift(sys.argv[1],sys.argv[2],int(sys.argv[3]))

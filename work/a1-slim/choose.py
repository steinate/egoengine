"""Search shaft roll for a reachable pinch while preserving the five native finger postures."""
from template import *
def score(h,d,k,s,b,e,T,pts,normal,targ):
    g=h.fk(d['local'],d['world_transform']);ix=np.unique(np.r_[np.arange(b,e,6),b,e-1]);skin=skin_points(RUN,s,g[ix],slice(None));obj=(skin-T[ix,None,:3,3])@T[ix,:3,:3];dom=np.load(RUN/'a1-joint-replan'/f'skin-{s}.npz')['dom'];grid=np.linspace(targ[:,1].min()-.013,targ[:,1].max()+.013,60);secs=[shaft(pts,y) for y in grid];cs=np.stack([x[0] for x in secs]);rs=np.stack([x[1] for x in secs]);y=obj[:,:,1];dx=obj[:,:,0]-np.interp(y,grid,cs[:,0]);dz=obj[:,:,2]-np.interp(y,grid,cs[:,2]);rx=np.interp(y,grid,rs[:,0]);rz=np.interp(y,grid,rs[:,1]);sd=(np.hypot(dx/rx,dz/rz)-1)*np.minimum(rx,rz)*1000;ds=[];side_dist=(dx*normal[0]+dz*normal[2])*1000
    for j,f in enumerate(['Thumb','Index','Mid','Ring','Pinky']):
        mask=(dom==h.idx(s+'_'+f+'3'))&(abs(y-targ[j,1])<.022)&((side_dist*(1 if j==0 else -1))>.5)
        ds.append(np.where(mask,np.abs(sd),35).min(1))
    ds=np.array(ds);penetration=np.where((y>=grid[0])&(y<=grid[-1]),-sd,0).max(1);floor=read(RUN/'a1-layout'/k/'fit.json')['table_corners'][0][2];desk=np.maximum(0,floor-skin[:,:,2].min(1))*1000
    return float(np.mean(np.minimum(ds.max(0),25))*2+np.quantile(ds.max(0),.9)+np.quantile(penetration,.95)*2+.45*penetration.max()+desk.max()*1.2)
def choose(k):
    base,c,T,pts=geometry(k);b,e=c['begin'],c['end'];h=Rig(RUN);side=c['side'];src=dict(np.load(base/'worker.npz'));init=dict(np.load(ROOT/'pinch/final'/k/'worker.npz'));rank=[]
    dst=ROOT/'choice_final/final'/k;dst.mkdir(parents=True,exist_ok=True)
    for variant in ['second_final','canonical_final']:
        conf=read(ROOT/variant/'final'/k/'pinch.json');HH=np.array(conf['canonical_hand_to_object']);fr=np.array(conf['native_finger_rotations']);tar=np.array(conf['surface_targets_m']);n=np.array(conf['thumb_outward']);center=shaft(pts,tar[:,1].mean())[0]
        for ang in [0,-35,35,-65,65,-95,95]:
            rot=Rotation.from_euler('y',ang,degrees=True).as_matrix();M=HH.copy();M[:3,:3]=rot@HH[:3,:3];M[:3,3]=rot@(HH[:3,3]-center)+center;targets=(tar-center)@rot.T+center
            d,armfit=carry(h,src,init,T,M,fr,side,b,e,center,k);sc=score(h,d,k,side,b,e,T,pts,rot@n,targets);rank.append((sc,variant,ang))
            if len(rank)==1 or sc<best:
                best=sc;config=dict(conf,selected_template=variant,roll_degrees=ang,canonical_hand_to_object=M.tolist(),surface_targets_m=targets.tolist(),thumb_outward=(rot@n).tolist(),selection_solver='choose.py');np.savez_compressed(dst/'worker.npz',**d);config['output_sha256']=sha(dst/'worker.npz');write(dst/'pinch.json',config)
            print(k,variant,ang,round(sc,2),flush=True)
    write(dst/'selection.json',rank)
if __name__=='__main__':choose(sys.argv[1])

"""Project actual interacting pads into the unchanged calibration of the released video."""
from gate import *
def examine(task):
    key,choice=task;row=specs[key]
    motion=Path(row['input']['worker']) if choice=='before' else folder/('candidate' if choice=='after' else choice)/key/'worker.npz'
    z=np.load(motion);g=fk(z['local'],prior['parents'],z['world_transform'])
    cam=np.load(run/'a1-camera-release/published'/key/row['view']/'extrinsics.npz')
    T=np.linalg.inv(cam['T_world_from_camera_usd']);K=cam['K_fx_fy_cx_cy']
    flag=np.zeros(len(g),bool);summ=[]
    for i,e in enumerate(row['windows']):
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));sk=skins[e['side'][0].upper()];mask=[]
        for f in range(a,b):
            p=sk.points(g[f])*.001
            pads=[1,2,3] if response(key,e,choice)=='push' else [0,1,2]
            v=np.stack([p[sk.tip[j]].mean(0) for j in pads])@T[f,:3,:3].T+T[f,:3,3]
            depth=-v[:,2];fx,fy,cx,cy=K[f];x=cx+fx*v[:,0]/np.where(abs(depth)<1e-9,1e-9,depth);y=cy-fy*v[:,1]/np.where(abs(depth)<1e-9,1e-9,depth)
            mask.append(not np.any((depth>.015)&(x>=0)&(x<640)&(y>=0)&(y<360)))
        flag[a:b]|=mask;summ.append(dict(event=i,outside=[[a+u,a+w] for u,w in spans(mask)]))
    return key,dict(variant=choice,motion_sha256=sha(motion),outside_frames=int(flag.sum()),intervals=spans(flag),events=summ)
if __name__=='__main__':
    choices=read(folder/'visible-choices.json')
    with ProcessPoolExecutor(8) as pool:r=dict(pool.map(examine,choices.items()))
    (folder/'pad_visibility.json').write_text(json.dumps(r));print(len(r),'calibrations')

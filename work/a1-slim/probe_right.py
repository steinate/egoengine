from pinch import *
from joints import geo
k='insert_the_markpen_in_penholder_right_arm';v=sys.argv[1];dr=ROOT/v/'final'/k;base,c,T,pts=geometry(k);cfg=read(dr/'pinch.json');s='R';b,e=c['begin'],c['end'];h=Rig(RUN);z=np.load(dr/'worker.npz');g=h.fk(z['local'],z['world_transform']);w=g[:,h.idx(s+'_Hand')];tar=np.array(cfg['surface_targets_m']);H=np.array(cfg['canonical_hand_to_object']);center=shaft(pts,tar[:,1].mean())[0];R=Rotation.from_euler('y',cfg.get('shaft_roll_rad',[0.]*len(g))).as_matrix();Hf=np.broadcast_to(H,w.shape).copy();Hf[:,:3,:3]=R@H[:3,:3];Hf[:,:3,3]=R@(H[:3,3]-center)+center
G=np.linalg.inv(T)@w;dom=np.load(RUN/'a1-joint-replan/skin-R.npz')['dom'];axis=np.linalg.norm(G[:,:3,3]-Hf[:,:3,3],axis=1);grid=np.linspace(tar[:,1].min()-.013,tar[:,1].max()+.013,51);sec=np.stack([np.r_[cc[[0,2]],rr] for cc,rr in (shaft(pts,i) for i in grid)])
for i in [b,b+9,300,388,416,427,440,458,474,489,e-2,e-1]:
 skin=skin_points(RUN,s,g[i:i+1],slice(None))[0];loc=(skin-w[i,:3,3])@w[i,:3,:3];a=loc@G[i,:3,:3].T+G[i,:3,3];pred=loc@Hf[i,:3,:3].T+Hf[i,:3,3];stats=[]
 for q in [a,pred]:
    y=q[:,1];cc=np.stack([np.interp(y,grid,sec[:,j]) for j in range(4)],1);inn=(1-np.linalg.norm((q[:,[0,2]]-cc[:,:2])/cc[:,2:],axis=1))*cc[:,2:].min(1);inn[(y<grid[0])|(y>grid[-1])]=0;j=inn.argmax();stats.append((round(float(inn[j]*1000),1),h.names[dom[j]]))
 print(i,'offset',round(axis[i]*1000,1),'rotation',round(geo(G[i,:3,:3]@Hf[i,:3,:3].T),1),'roll',round(np.rad2deg(cfg.get('shaft_roll_rad',[0.]*len(g))[i])),stats)

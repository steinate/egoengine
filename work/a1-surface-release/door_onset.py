from fit_surface import *
k='open_the_microwave_right_arm_part1';r=next(a for a in rows if a['key']==k);p=root/'smooth'/k/'worker.npz';z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);cfg=read(p.with_name('config.json'));m=r['config']['views']['tasks']['input'];ev=cfg['interaction_windows'][0];sc,M=surface(Geometry(run,dict(m,key=k)),ev);T=np.linalg.inv(M);s=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R');n=len(g);dt=Rotation.from_matrix(T[1:,:3,:3]@T[:-1,:3,:3].swapaxes(1,2)).magnitude()*180/np.pi
print('angular motion',runs(np.r_[False,dt>.05],np.arange(n),3))
out=[]
for f in range(128):
 d=sc.compute_distance(tensor(s.points(g[f])*.001@M[f,:3,:3].T+M[f,:3,3]),nthreads=1).numpy()*1000
 out.append([float(d.min()),float(sorted(d[ids].min() for ids in s.tip)[1])])
print('near hand',runs(np.array(out)[:,0]<3,np.arange(128),3),'near two pads',runs(np.array(out)[:,1]<6,np.arange(128),3))
(root/'door-start.json').write_text(json.dumps(dict(per_frame_gap_mm=out,angular_velocity_deg_per_frame=dt.tolist())))

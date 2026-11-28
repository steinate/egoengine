"""Retain the material pinch until the pen has lifted, then recover the wrist gradually."""
from trajectory import *
k='insert_the_markpen_in_penholder_right_arm';row=specs[k];e=row['windows'][0];src=folder/'trajectory'/k;z=dict(np.load(src/'worker.npz'));g=fk(z['local'],prior['parents'],z['world_transform']);W=g[:,names.index('R_Hand')];sc,M=surface(Geometry(run,dict(row['input'],key=k)),e);T=np.linalg.inv(M);fr=np.arange(len(W))
cfg=read(folder/'pinchroll0'/k/'config.json');axis=np.array(cfg['material_axis']);center=np.array(cfg['center'])
for idx,(stop,duration) in enumerate([(352,15),(366,23),(385,34),(410,38),(455,45),(512,27),(335,11),(360,42)]):
    t=ease((fr-184)/30)*ease((stop-fr)/duration);rot=R.from_rotvec(axis*np.deg2rad(cfg['angle_deg'])*t[:,None]).as_matrix();rel=M@W
    rel[:,:3,:3]=rot@rel[:,:3,:3];rel[:,:3,3]=(rot@(rel[:,:3,3]-center)[:,:,None])[:,:,0]+center;x=z['local'].copy();realize(x,g,'R',T@rel);o=folder/('penrelease'+str(idx))/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));cfg1=dict(cfg,recover_by=stop,recover_frames=duration,worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__));(o/'config.json').write_text(json.dumps(cfg1))

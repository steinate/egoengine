"""Check whether the opening starts before the source annotation but after physical contact in the full episode."""
from fit_surface import *
k='open_the_microwave_right_arm_part1';r=next(t for t in rows if t['key']==k);src=root/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));assert sha(src)==cfg['motion']['sha256']
m=r['config']['views']['tasks']['input'];e=cfg['interaction_windows'][0];D,it=surface(Geometry(run,dict(m,key=k)),e);T=np.linalg.inv(it);H,ht=shell_geometry(m);z=np.load(src);G=fk(z['local'],prior['parents'],z['world_transform']);sk=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R');tr=np.load(run/'a1-slender-grip/skin-R.npz')['tri'];ed=np.unique(np.sort(np.concatenate([tr[:,[0,1]],tr[:,[1,2]],tr[:,[2,0]]]),axis=1),axis=0);ii=np.arange(len(T));trace=[];rot=Rotation.from_matrix(T[:,:3,:3]@T[0,:3,:3].T).magnitude()*180/np.pi
for f in ii:
 p=sk.points(G[f])*.001;distances=[];hits=[]
 for scene,mat in [(D,it[f]),(H,ht[f])]:
    pp=p@mat[:3,:3].T+mat[:3,3];ds=scene.compute_distance(tensor(pp),nthreads=1).numpy();ee=ed[ds[ed].min(1)<.020];hits.append(raycross(scene,pp,ee) if len(ee) else 0);distances.append(ds)
 ds=distances[0];trace.append([ds.min()*1000,sorted(ds[t].min()*1000 for t in sk.tip)[1],*hits])
a=np.asarray(trace);rot=rot-rot[0];start=int(np.flatnonzero(rot>.20)[0]);s=start
res={'worker_sha256':sha(src),'start':s,'threshold_deg_since_frame_zero':.20,'source_label':int(e.get('start',e.get('begin'))),'observed_contact_lead_frames':0,'target_crossing':runs(a[:,2]>=3,ii,3),'housing_crossing':runs(a[:,3]>=4,ii,4),'two_finger_gap_peak_prestart_mm':float(a[s-7:s+1,1].max()),'second_pad_onset_8mm':runs(a[:,1]<=8,ii,3),'single_pad_onset_3mm':runs(a[:,0]<=3,ii,3),'door_rotation_deg':rot.tolist()}
for f in range(s,-1,-1):
 if a[f,1]>8 or a[f,0]>3:break
 res['observed_contact_lead_frames']=s-f
(root/'door-proof.json').write_text(json.dumps(res));print({k:v for k,v in res.items() if k!='door_rotation_deg'})

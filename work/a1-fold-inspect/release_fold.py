"""Qualify the revised left arm against original motion, garment material and optical visibility."""
from fold_data import *
from joints import read,write
from refine import inspect
from verify import run_check
from shoulder import humeral
from contact import skin_points
import shutil,hashlib
def gate(k,label):
    repo=run/'a1-joint-replan';root=folder/label;task=root/'tasks'/k;dr=root/'final'/k;dr.mkdir(parents=True,exist_ok=True)
    orig=read(run/'a1-recorded-camera/tasks'/k/'input.json');cfg=read(task/'input.json');ff=Path(cfg['worker']);d=dict(np.load(ff));oldcfg=read(folder/'tasks'/k/'input.json');old=np.load(oldcfg['worker']);src=np.load(orig['worker']);h=Rig(run);t=np.load(task/'extrinsics.npz')['timestamp_s'];z=np.load(task/'extrinsics.npz');gm=h.fk(d['local'],d['world_transform'])
    for n in d.keys()-{'local'}:np.testing.assert_array_equal(d[n],old[n])
    np.testing.assert_array_equal(d['local'][:,:,:3,3],old['local'][:,:,:3,3]);unmodified=[i for i,n in enumerate(h.names) if not n.startswith('L_') or not any(b in n for b in ['Clavicle','Upperarm','Forearm','Hand','Thumb','Index','Mid','Ring','Pinky'])]
    np.testing.assert_array_equal(d['local'][:,unmodified],old['local'][:,unmodified]);assert cfg['worker_sha256']==hashlib.sha256(ff.read_bytes()).hexdigest()
    shutil.copy2(ff,dr/'worker.npz');linkroot=repo
    for side in 'LR':
        path=root/f'skin-{side}.npz'
        if not path.exists():
            try:path.symlink_to(linkroot/path.name)
            except FileExistsError:pass
    ck=inspect(h,run,k,d,h.fk(src['local'],src['world_transform']),t,orig);ck.update(sha256=cfg['worker_sha256'],source_sha256=orig['worker_sha256'],method='bounded left arm around original garment material points');write(dr/'check.json',ck);run_check(run,root,k);raw=read(dr/'verify.json');write(dr/'axes.json',dict(worker=ck['sha256'],before=evaluate(h,old['local']),after=evaluate(h,d['local'])))
    ax=read(dr/'axes.json');assert ck['limits_ok'] and max(r['max_excess_deg'] for r in ax['after'].values())<=.1
    vis=read(task/'visibility.json');cnt=np.load(task/'visibility.npz')['pixels'];con=read(task/'fold-contact.json');baseline=read(folder/'tasks'/k/'fold-contact.json')
    assert len(t)==len(cnt)==vis['frames']==1200 and cnt[:,1].min()>=120 and not vis['hand_outside'] and not vis['in_frame_fully_hidden'] and vis['proximal_on_hand_frames']==0,(k,vis)
    digits=cnt[:,9]+cnt[:,10];assert int(digits.min())>=60,(k,int(digits.min()))
    if cfg.get('ego_mesh')=='left_sleeve':
        assert not vis['disconnected_from_frame_edge'],(k,vis['disconnected_from_frame_edge'][:20])
    assert con['table_mm']>=-2.0 and con['wrist_deg'][0]<=7.0 and con['wrist_deg'][1]<=72.0,con
    for a,b in zip(con['events'],baseline['events']):
        assert (a['begin'],a['end'])==(b['begin'],b['end']) and max(np.array(a['p95'])-b['p95'])<1 and max(a['p95'])<5 and a['opposed']>=.97*(a['end']-a['begin']),(a,b)
    assert not set(raw['reasons'])-{'contact landmark displacement'},raw['reasons']
    raw['prior_landmark_diagnostics']=raw['reasons'];raw['reasons']=[];raw['fold_visibility']=dict(min_visible_pixels=int(cnt[:,1].min()),min_visible_finger_pixels=int(digits.min()),floating_arm_frames=len(vis.get('disconnected_from_frame_edge',[])),frames=len(t),cloth_points_sha256=vis['cloth_points_sha256'],visible_frames=int((cnt[:,1]>0).sum()),min_visible_fraction=float((cnt[:,1]/cnt[:,0]).min()),left_contacts=con['events'],minimum_table_clearance_mm=con['table_mm'])
    write(dr/'verify.json',raw);hum=read(repo/'humeral.json')[k]
    for side in 'LR':
        v=abs(humeral(h,d['local'],side));hum['after'][side]=dict(peak_deg=round(float(v.max()),2),over_90_frames=int((v>90).sum()),frame=int(v.argmax()));assert v.max()<=90.02
    events=[];M=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy']
    for e in windows(orig):
        side=e['side'][0].upper();b,en=e['begin'],e['end'];p=skin_points(run,side,gm)[b:en,e.get('digits',list(range(5)))];cv=p@M[b:en,:3,:3].transpose(0,2,1)+M[b:en,None,:3,3];dep=cv[:,:,2];uv=cv[:,:,:2]/np.maximum(.0001,dep[:,:,None])*K[b:en,None,:2]+K[b:en,None,2:];inside=(dep>.015)&(uv[:,:,0]>=1)&(uv[:,:,0]<639)&(uv[:,:,1]>=1)&(uv[:,:,1]<359);events.append(dict(start=b,end=en,side=side,fraction=float(inside.any(1).mean())))
    fraction=sum(e['fraction']*(e['end']-e['start']) for e in events)/sum(e['end']-e['start'] for e in events)
    write(dr/'publication.json',dict(humeral=hum,visibility={'tasks':events},release=dict(worker=raw['worker'],kinematic_reasons=[],visibility_reasons=[],in_frame_fraction={'tasks':fraction},publish=True)));shutil.copy2(task/'visibility.npz',dr/'fold-visibility.npz');shutil.copy2(task/'fold-contact.json',dr/'fold-contact.json');print(k,label,raw['fold_visibility'],flush=True)
if __name__=='__main__':gate(*sys.argv[1:3])

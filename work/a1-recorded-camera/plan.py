"""Resolve the selected Worker, matching episode, robot recording and camera. Run on the production host."""
import hashlib, json, sys, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

OUT=Path(__file__).resolve().parent
RUN=OUT.parent
ART=RUN/'a1-articulation'
HOI=RUN/'a1-hoi-refinement'
REPLAY=RUN/'a1-five-replays'
LAY=RUN/'a1-layout'
BASIC=RUN/'a1-basic-review'
QUALITY=RUN/'a1-hoi-quality'
FF=RUN.parent/'egoengine/work/robodojo-human/media-bin/ffprobe'
read=lambda p:json.loads(p.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(p,value):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=1));t.replace(p)
def mat7(vals):
    v=np.asarray(vals)
    if v.shape[1:]!=(7,): raise ValueError('unsupported release pose '+str(v.shape))
    M=np.tile(np.eye(4),(len(v),1,1));M[:,:3,3]=v[:,:3];M[:,:3,:3]=Rotation.from_quat(v[:,[4,5,6,3]]).as_matrix()
    return M
def video_shape(f):
    v=json.loads(subprocess.check_output([FF,'-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',f]))['streams'][0];return v
def pick_worker(key, options, tracksha=None):
    for p in options:
        if (p/'worker.npz').is_file():
            info=read(p/'retarget.json') if (p/'retarget.json').exists() else {}
            if tracksha and info.get('trajectory_sha256') not in (None,tracksha):continue
            return p/'worker.npz'
    raise ValueError('no matched selected skeleton')
def entries():
    paths=list(REPLAY.glob('*/release-provenance.json'))
    scenes={}
    for p in paths:
        v=read(p);k=Path(v['archive']).name.removesuffix('.tar.gz')
        scenes.setdefault(k,[]).append(p.parent)
    bank={}
    for top in [RUN/k for k in ['a1-coverage','a1-coverage-reach','a1-coverage-stance','a1-coverage-viewfit','a1-coverage-optics','a1-contact-expansion']]:
        for f in top.glob('*/render.json'):
            try:
                v=read(f);bank.setdefault(v['worker_sha256'],[]).append(f.parent)
            except (KeyError,ValueError):pass
    return scenes,bank
SCENES,BANK=entries()
def task(r):
    key=r['key']; k={'organize_the_colorful_cups':'organize_colorful_cups'}.get(key,key); out=OUT/'tasks'/key;out.mkdir(parents=True,exist_ok=True)
    category=r['category']; layout=None; src={}; scene=None; track=None; raw=None; pqfile=None
    if category=='articulation_tasks':
        base=ART/k;src=read(base/'source.json')
        original=REPLAY/('art_'+k)
        if k=='close_the_laptop' and (HOI/'a1-five-replays'/('art_'+k)/'replay.usdc').exists():original=HOI/'a1-five-replays'/('art_'+k)
        if original.parent.parent==HOI:src=read(HOI/'inputs'/k/'source.json')
        scene=original/'replay.usdc';track=original/'trajectory.npz'
        digest=sha(track)
        candidates=[]
        if k=='pull_the_storagefurniture_left_arm_bottom':candidates.append(HOI/'three-task/drawer-contact-v10')
        if k=='rotate_the_left_hearth_right_arm_clockwise':candidates.append(HOI/'three-task/knob')
        for suf in ['stable-front-final','stable-front-after','thumb-clear','stable-final','stable-guard','stable-arm','stable-grasp','continuous','final']:
            candidates.append(HOI/(k+'-'+suf))
        candidates.append(base)
        worker=pick_worker(k,candidates,digest)
        src['parquet']=src['table']
    elif (LAY/k/'fit.json').is_file():
        layout=LAY/k;fit=read(layout/'fit.json');scene=layout/'scene.usda'
        worker=pick_worker(k,[QUALITY/k,layout])
        if fit['kind']=='legacy':
            original=Path(fit['source']).parent;track=original/'trajectory.npz'
            src=read(original/'episode.json')
        else:
            src=read(BASIC.joinpath(k,'retarget.json'));track=BASIC/k/'trajectory.npz'
            original=Path(fit['source']).parent
    else:
        groups=SCENES.get(k,[])
        if not groups:
            groups=[p for alias,paths in SCENES.items() if any(Path(x).name==alias+'.tar.gz' for x in r['archives']) for p in paths]
        if (not groups or k=='watering_plants_right_arm') and (BASIC/k/'retarget.json').is_file():
            original=BASIC/k;src=read(original/'retarget.json');scene=original/'set.usda';track=original/'trajectory.npz';worker=original/'worker.npz'
        else:
            match=[]
            for gr in groups:
                sc=gr/'replay.usdc';tr=gr/'trajectory.npz'
                if not sc.is_file() or not tr.is_file():continue
                info=read(gr/'episode.json');h=sha(tr)
                for w in BANK.get(r.get('prior_hash'),[]):
                    if read(w/'render.json').get('source_trajectory_sha256')==h:
                        m=read(w/'render.json').get('source_stage_sha256')==sha(sc);match.append((m,gr,w))
            if not match:raise ValueError('no episode-verified scene and selected skeleton')
            _,original,w=max(match,key=lambda v:v[0]);src=read(original/'episode.json');scene=original/'replay.usdc';track=original/'trajectory.npz';worker=w/'worker.npz'
            if k == 'sort_the_rubbish_1l1r':
                corrected = REPLAY / 'sort_the_rubbish_part1_tablefit'
                fixed_track = corrected / 'trajectory.npz'
                fixed_src = read(corrected / 'episode.json')
                if sha(fixed_track) != sha(track) or fixed_src['raw'] != src['raw']:
                    raise ValueError('Fixture scene and recorded episode differ')
                original, scene, track, src = corrected, corrected/'replay.usdc', fixed_track, fixed_src
    srcpq=src.get('published_parquet') or src.get('parquet');pqfile=Path(srcpq) if srcpq else None
    raw=Path(src['raw']) if src.get('raw') else None
    choices=[]
    if src.get('release_video'):choices.append(Path(src['release_video']))
    if pqfile:choices.extend(pqfile.parents[2].glob('videos/*/images.rgb.head/'+pqfile.stem+'.mp4'))
    for field in ['production_robot','robot','video','raw_video']:
        if src.get(field):choices.append(Path(src[field]))
    if raw:choices.append(raw/'images.rgb.head/demo.mp4')
    movie=next((p for p in choices if p.is_file()),None)
    if movie is None:raise ValueError('missing robot recording')
    d=np.load(worker); idx=d['source_frame'].astype(int);n=len(idx)
    if not np.array_equal(idx,np.arange(n)):raise ValueError('non-identity source frame mapping, needs explicit alignment')
    video=video_shape(movie)
    if int(video['nb_frames'])!=n:raise ValueError('robot frame count differs from skeleton')
    t=np.load(track) if track and track.is_file() else {}
    fields=set(pq.ParquetFile(pqfile).schema_arrow.names) if pqfile and pqfile.is_file() else set()
    pub={'head_camera_to_robot_extrinsics','states.robot_to_env_pose','head_camera_intrinsics'}
    comparison={};Kraw=None
    if pub<=fields:
        table=pq.read_table(pqfile,columns=list(pub|{'frame_index','timestamp'}))
        assert np.array_equal(np.asarray(table['frame_index']),idx)
        cv=mat7(table['states.robot_to_env_pose'].to_pylist()) @ mat7(table['head_camera_to_robot_extrinsics'].to_pylist())
        usd=cv@np.diag([1.,-1.,-1.,1.])
        intr=np.array(table['head_camera_intrinsics'].to_pylist());K=intr.copy()
        clock=np.asarray(table['timestamp'],float); camera_source=str(pqfile);convention='published OpenCV camera to robot to environment'
        if 'camera2env_head' in t:
            rawT=t['camera2env_head']
            comparison=dict(max_translation_m=float(np.linalg.norm(usd[:,:3,3]-rawT[:,:3,3],axis=1).max()),max_axis_error=float(abs(usd[:,:3,:3]-rawT[:,:3,:3]).max()))
            if comparison['max_translation_m']>.002 or comparison['max_axis_error']>.003:raise ValueError('camera convention/episode mismatch '+str(comparison))
    elif 'camera2env_head' in t:
        usd=np.array(t['camera2env_head']);cv=usd@np.diag([1.,-1.,-1.,1.]);Kraw=t['K_head']
        wh=src.get('raw_head') or (video_shape(raw/'images.rgb.head/demo.mp4') if raw else None)
        if not wh:raise ValueError('missing native resolution for raw camera')
        W,H=int(wh['width']),int(wh['height'])
        K=np.tile([Kraw[0,0]*640/W,Kraw[1,1]*360/H,Kraw[0,2]*640/W,Kraw[1,2]*360/H],(n,1))
        clock=np.array(d['time']);camera_source=str(track);convention='generation camera2env_head in USD optical axes'
    elif src.get('npz') and layout and fit['kind']=='cloth':
        data=Path(src['npz']);sidecar=data.parent.parent/'camera'/(data.stem+'_exts.npz')
        usd=np.load(sidecar)['primary_exts'];cv=usd@np.diag([1.,-1.,-1.,1.])
        K=np.tile([323.52,323.17,320,180],(n,1));clock=np.array(d['time'])
        camera_source=str(sidecar);convention='Garment primary_exts Blender camera matrix_world; K from MeisterRender/render_lift2.py'
    elif raw:
        import io
        sys.path.insert(0,str(RUN/'a1-coverage'))
        from extra import lmdb,Safe
        with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as txn:
            get=lambda key:Safe(io.BytesIO(txn.get(key.encode()))).load()
            cfg=get('json_data')
            if txn.get(b'observation/top_camera/camera2env_pose'):
                M=np.asarray(get('observation/top_camera/camera2env_pose'));native=np.asarray(cfg['observation/top_camera/camera_params'])
                change=np.eye(4);change[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
                cv=M@change;usd=cv@np.diag([1.,-1.,-1.,1.])
                points=np.array(get('tcp_3d_trace'));uv=np.array(get('observation/top_camera/tcp_2d_trace'))
                xyz=(points-cv[:,:3,3][:,None])@cv[:,:3,:3];h=xyz@native.T
                residual=np.linalg.norm(h[:,:,:2]/h[:,:,2:]-uv,axis=-1)
                comparison={'tcp_reprojection_p99_native_px':float(np.nanpercentile(residual,99))}
                if comparison['tcp_reprojection_p99_native_px']>1:raise ValueError(str(comparison))
                convention='GenManip top camera (+X forward, +Z up), verified against recorded 2D TCP trace'
            else:
                keys=[v for v in read(raw/'lmdb/info.json') if v.endswith('camera_params')]
                usd=np.asarray(get('camera2env_pose')).reshape(n,len(keys),4,4)[:,keys.index('head_camera_params')]
                cv=usd@np.diag([1.,-1.,-1.,1.]);native=np.asarray(cfg['head_camera_params'])
                convention='generation camera2env_pose in USD axes, named head index from lmdb/info.json'
            K=np.tile([native[0,0]/2,native[1,1]/2,native[0,2]/2,native[1,2]/2],(n,1))
            clock=np.array(d['time']);camera_source=str(raw/'lmdb')
    else:raise ValueError('no head camera in parquet or replay trajectory')
    if not scene.is_file():raise ValueError('missing scene '+str(scene))
    if len(clock)!=n or not np.allclose(clock,d['time'],atol=1e-4):raise ValueError('source timestamps differ')
    assert usd.shape==(n,4,4) and np.isfinite(usd).all() and np.allclose(np.linalg.det(usd[:,:3,:3]),1,atol=1e-4)
    if not np.all((K[:,2]>0)&(K[:,2]<640)&(K[:,3]>0)&(K[:,3]<360)):raise ValueError('K resolution mismatch')
    np.savez_compressed(out/'extrinsics.npz',frame_index=idx,timestamp_s=clock,T_world_from_camera_cv=cv,T_camera_cv_from_world=np.linalg.inv(cv),T_world_from_camera_usd=usd,K_fx_fy_cx_cy=K)
    meta=dict(key=key,category=category,frames=n,worker=str(worker),worker_sha256=sha(worker),stage=str(scene),layout=str(layout) if layout else None,original=str(original),robot=str(movie),video=video,parquet=str(pqfile) if pqfile else None,raw=str(raw) if raw else None,camera_source=camera_source,convention=convention,crosscheck=comparison,K=K[0].tolist(),first_camera_to_world_cv=cv[0].tolist(),camera_motion_m=float(np.max(np.linalg.norm(cv[:,:3,3]-cv[0,:3,3],axis=1))))
    atomic(out/'input.json',meta);return key,'ready'
def attempt(r):
    try:return task(r)
    except Exception as exc:return r['key'],type(exc).__name__+': '+str(exc)
if __name__=='__main__':
    rows=[r for r in read(OUT/'tasks.json') if r.get('has_prior')]
    previous=read(OUT/'plan.json') if (OUT/'plan.json').exists() else {}
    if '--retry' in sys.argv:rows=[r for r in rows if previous.get(r['key'])!='ready']
    with ThreadPoolExecutor(4) as pool:
        result={**previous,**dict(pool.map(attempt,rows))}
    atomic(OUT/'plan.json',result)
    from collections import Counter
    print(Counter(result.values()),flush=True)

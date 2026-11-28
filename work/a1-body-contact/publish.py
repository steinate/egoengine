"""Rebuild the offline comparison and replay archive from verified body-contact solutions."""
from pathlib import Path
import json,sys,shutil,os,subprocess,zipfile
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-slim'))
from assemble import ART, PAGE, ARCHIVE, install,read,write,sha
from resolve import array_sha,apply
base=ART/'a1-idle-review';old=base/'release';store=ART/'a1-body-contact';inc=store/'incoming';out=store/'release'
primary='open_the_microwave_right_arm_part1'
def publish(task=None, cohort=None):
    dest_store=(store/'cohorts'/cohort.stem if cohort else store if task is None else store/'by-task'/task)
    out=dest_store/'release'
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists():shutil.copytree(old,out,copy_function=os.link,ignore=shutil.ignore_patterns('*.html'))
    records={p.stem:read(p) for p in (inc/'before').glob('*.json')};assert len(records)==90
    select=[k for k,r in records.items() if max(x['peak_mm'] for x in r.values())>22]
    assert primary in select
    if task is not None:
        assert task in select
        select=[task]
    if cohort:
        verified=read(cohort)
        assert primary in verified and set(verified)<=set(select)
        select=list(verified)
    patched=[]
    release=read(old/'release.json');hum=read(old/'humeral.json')
    patches={'code/a1-body-contact/'+p.name:p for p in here.glob('*.py')}
    patches['replay.py']=here.parent/'a1-slim/replay.py'
    patches['code/a1-body-contact-view/worker_skin.py']=here.parent/'a1-body-contact-view/worker_skin.py'
    snapshots={}
    with zipfile.ZipFile(base/'worker-release.zip') as oldzip:
        index=json.loads(oldzip.read('index.json'));idx={r['key']:r for r in index['tasks']}
        for k in sorted(records if task is None and not cohort else select):
            cfg=read(old/'final'/k/'config.json');dst=out/'final'/k;src=inc/'final'/k
            corr=k in select
            a=dict(method='20 supporting planes per horizontal section of the Worker jacket in chest coordinates; native skinned hands and forearms at every frame',severe_threshold_mm=22,before=records[k],replanned=corr)
            if corr:
                check=read(src/'check.json');assert check['ok'];n=check['frames']
                motion=sha(src/'worker.npz');assert motion==check['worker']
                after=read(src/'body-audit.json')
                assert max(x['peak_mm'] for x in after.values())==check['peak']
                a.update(after=after,solver=read(src/'solver.json'),validation=check,seed=cfg['motion']['sha256'])
                assert a['solver']['seed']==a['seed']
                axes=read(src/'axes.json');native=read(src/'native.json');assert axes['worker']==motion
                ck=read(old/'final'/k/'check.json');vr=read(old/'final'/k/'verify.json')
                for v,row in cfg['views'].items():
                    job=inc/'review'/v/k;meta=read(job/'input.json');r=read(job/'render.json')
                    assert r['inputs']==[motion,row['camera_sha256'],row['stage_sha256'],row['robot_sha256']] and r['frames']==row['frames']==n
                    assert sha(job/'pair.mp4')==r['output_sha256'] and sha(job/'extrinsics.npz')==row['camera_sha256'] and r['max_pts_error_s']<.001 and r['max_camera_matrix_error']<1e-7
                    exposure=read(job/'exposure-check.json')
                    assert exposure['dark_frames']==0 and exposure['video']==r['output_sha256']
                    for field in ('stage','original','robot','layout'):assert row['input'].get(field)==meta.get(field)
                    row.update(input=meta,video_sha256=r['output_sha256'])
                    if meta.get('ego_full_garment'):
                        assert v!='front'
                        row['renderer_sha256']={name:sha(here.parent/('a1-body-contact-view' if name=='worker_skin.py' else 'a1-idle-review')/name) for name in ['render.py','worker_skin.py','guard.py','front_skin.py']}
                    for name in ('input.json','pair.mp4','render.json','extrinsics.npz'):install(job/name,out/'review'/v/k/name)
                    for name in ('input.json','render.json'):patches[k+'/views/'+v+'/'+name]=job/name
                    if v=='front':
                        row['framing']['rendered_worker_sha256']=motion
                        for name in ('framing.json','video-check.json'):
                            fp=out/'review'/v/k/name
                            if name=='framing.json':write(fp,row['framing'])
                            else:install(job/name,fp)
                            patches[k+'/views/'+v+'/'+name]=fp
                cfg['motion']['sha256']=motion
                cfg['matched_motion_path']='a1-body-contact/final/'+k;cfg['selected_method']='Native Worker IK with torso collision and object contact constraints'
                for item in cfg['checkpoints']:item['matches_release']=False
                cfg['checkpoints'].append(dict(stage=cfg['matched_motion_path'],method=cfg['selected_method'],matches_release=True,worker_sha256=motion))
                cfg['solver'].update(selected_checkpoint=cfg['matched_motion_path'],body_contact_pass='body-contact.json')
                # The parked intervals still apply. Revalidate their camera visibility on the new skin.
                idle=cfg['idle_arm_solution'];idle['worker']=motion
                for side in 'LR':
                    assert check['sides'][side]['park_intrusions']==0
                cfg['idle_arm_solution']['body_contact_recheck']=dict(worker=motion,parked_hand_or_forearm_visible_frames=0)
                vr['idle_arm_pass']=idle
                release[k]['worker']=motion;cfg['validation']=release[k]
                hum[k]['after']={s:v['humerus'] for s,v in native['sides'].items()}
                world={s:{n:v[n] for n in ('world_step_deg','world_half_second_deg')} for s,v in check['sides'].items()}
                ck.update(sha256=motion,method=cfg['selected_method'],scores=native['scores'],worst_frames=native['worst_frames'],landmarks={s:v['landmarks'] for s,v in native['sides'].items()})
                vr.update(worker=motion,world_wrist=world,humeral_peak_deg=max(v['peak_deg'] for v in hum[k]['after'].values()),contact_p95_mm=max(v['hold_p95_mm'] for v in ck['landmarks'].values()),contact_peak_mm=max(v['hold_max_mm'] for v in ck['landmarks'].values()))
                if cohort:
                    contact=read(src/'grasp.json');assert contact['worker']==motion and verified[k]==motion
                    assert contact['events'] and all('missing' not in e and e['near_p95_mm']<=10 and (e.get('mode') in ('press','push') or e['two_p95_mm']<=10) for e in contact['events'])
                    a['target_contact']=contact;patches[k+'/grasp.json']=src/'grasp.json';install(src/'grasp.json',dst/'grasp.json')
                vr['body_contact']=a
                idx[k].update(sha256=motion,wrist=world,humeral=hum[k]['after'],front_video_sha256=cfg['views']['front']['video_sha256'],contact_p95_mm=vr['contact_p95_mm'],contact_peak_mm=vr['contact_peak_mm'])
                with np.load(ART/'a1-front-review/seeds'/k/'pre-ik-worker.npz') as seed,np.load(src/'worker.npz') as sol:
                    jj=np.flatnonzero((seed['local']!=sol['local']).any(axis=(0,2,3)))
                    values=dict(joint_indices=jj,fitted_transforms=sol['local'][:,jj])
                    for name in sol:
                        if name!='local' and not np.array_equal(seed[name],sol[name]):values['replace_'+name]=sol[name]
                    coeff=src/'ik-parameters.npz';np.savez_compressed(coeff,**values)
                    with np.load(coeff) as pars:rebuilt=apply(seed,pars)
                    assert all(np.array_equal(v,sol[n]) for n,v in rebuilt.items())
                    cfg['fitted_parameters'].update(sha256=sha(coeff),native_joint_indices=jj.tolist(),result_arrays={n:array_sha(v) for n,v in rebuilt.items()})
                    cfg['ik_reconstruction']['coefficients_sha256']=sha(coeff)
                for name,r in [('check.json',ck),('verify.json',vr),('axes.json',axes)]:write(dst/name,r)
                for name in ('worker.npz','ik-parameters.npz'):install(src/name,dst/name)
                for name in ('check.json','verify.json','axes.json','worker.npz','ik-parameters.npz'):patches[k+'/'+name]=dst/name
                patched.append(k)
            cfg['body_contact']=a
            write(dst/'body-contact.json',a);write(dst/'config.json',cfg)
            patches[k+'/config.json']=dst/'config.json';patches[k+'/body-contact.json']=dst/'body-contact.json'
            snapshots[k]=a
        if cohort:
            for k,original in records.items():
                if k in select or max(v['peak_mm'] for v in original.values())<=22:continue
                reason={'flip_the_package_on_conveyor':'parcel contact pending','store_the_toothbrushes_part2':'toothbrush contact pending','watering_plants_left_arm':'watering view pending'}.get(k,'body refit pending')
                release[k]['review_reasons']=list(dict.fromkeys([*release[k].get('review_reasons',[]),reason]))
                dst=out/'final'/k
                cfg=read(old/'final'/k/'config.json')
                cfg['body_contact_review']={'current_page':'last published motion','pending_new_solution':True,'prior_collision':original}
                write(dst/'config.json',cfg);patches[k+'/config.json']=dst/'config.json'
                snapshots[k]=cfg['body_contact_review']
        for f,v in [('release.json',release),('humeral.json',hum)]:write(out/f,v);patches[f]=out/f
        write(dest_store/'index.json',index);patches['index.json']=dest_store/'index.json'
        write(dest_store/'body-contact-audit.json',snapshots);patches['body-contact-audit.json']=dest_store/'body-contact-audit.json'
        archive=dest_store/'worker-release.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as dest:
            for entry in oldzip.infolist():
                if entry.filename not in patches:dest.writestr(entry,oldzip.read(entry))
            for name,f in patches.items():dest.write(f,name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    env=dict(os.environ,A1_JOINT_ROOT=str(out),NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
    gen=here.parent/'a1-recorded-camera'
    subprocess.run([sys.executable,gen/'publish.py','--joint-review','--joint-staging','--html-only'],env=env,check=True)
    page=out/'机械臂与人手对照.html'
    for test in (gen/'check-viewer.cjs',here.parent/'a1-front-review/check-front.cjs'):subprocess.run(['node',test,page],env=env,check=True)
    install(archive,ARCHIVE);install(page,PAGE)
    for k in snapshots:install(out/'final'/k/'config.json',here.parent/'a1-slim/configs'/(k+'.json'))
    write(ART/'a1-current-worker-release.json',dict(directory=str(out.relative_to(ART))))
    print('Published',len(patched),'corrected tasks',flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--task', choices=[primary])
    parser.add_argument('--cohort',type=Path)
    args=parser.parse_args();publish(args.task,args.cohort)

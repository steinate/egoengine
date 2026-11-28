"""Install only the checked production camera and the level, table-normal frontal stream."""
from pathlib import Path
import os,json,sys,shutil,subprocess,zipfile,hashlib
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'a1-slim'))
from assemble import ART,PAGE,ARCHIVE,read,write,sha,install
base=ART/'a1-body-contact/cohorts/clean-reviewed';area=ART/'a1-camera-release'
def publish(final):
    label='release' if final else 'official-preview';out=area/label
    if not out.exists():shutil.copytree(base/'release',out,copy_function=os.link,ignore=shutil.ignore_patterns('*.html'))
    coverage=read(area/'contact-visibility.json');release=read(base/'release/release.json')
    proof=read(area/'official-camera.json');install(area/'official-camera.json',out/'official-camera.json')
    staged=area/'incoming/front';patches={};index=read(base/'index.json');by={r['key']:r for r in index['tasks']}
    absent=set(read(area/'front-failures.json')) if (area/'front-failures.json').is_file() else set()
    for k,r in proof.items():
        dest=out/'final'/k;cfg=read(base/'release/final'/k/'config.json');v=cfg['default_view'];assert r['ok'] and v==r['recorded_view']
        orig=cfg['views'][v];cfg['views']={v:orig}
        assert orig['camera_sha256']==sha(out/'review'/v/k/'extrinsics.npz')
        vis=coverage[k];assert vis['worker_sha256']==cfg['motion']['sha256']
        cfg['official_camera_verification']=r;cfg['default_view']=v
        cfg['recorded_contact_visibility']=vis
        if vis['longest_gap']>=15:
            release[k]['review_reasons']=list(dict.fromkeys([*release[k].get('review_reasons',[]),'official hold crop']))
        reasons=release[k].setdefault('review_reasons',[])
        if k=='rotate_the_left_hearth_right_arm_counterclockwise' and 'visible mesh artifact' not in reasons:
            reasons.append('visible mesh artifact')
        if final and k in absent:
            cfg['front_review_pending']=True
            reasons.append('front camera obstructed')
            by[k].pop('front_video_sha256',None)
        cfg['validation']=release[k]
        if final and k not in absent:
            dr=staged/k;f=read(dr/'framing.json');m=read(dr/'input.json');rr=read(dr/'render.json')
            assert f['table_source'] and f['pitch_deg']==f['roll_deg']==0 and f['table_edge_vertical_difference_px']<1e-5
            assert rr['inputs']==[cfg['motion']['sha256'],sha(dr/'extrinsics.npz'),orig['stage_sha256'],orig['robot_sha256']] and sha(dr/'pair.mp4')==rr['output_sha256']
            assert rr['max_camera_matrix_error']<1e-7 and rr['max_pts_error_s']<.001 and rr['frames']==orig['frames'] and f['rendered_worker_sha256']==cfg['motion']['sha256']
            of=read(base/'release/final'/k/'config.json')['views']['front']
            renderer={name:sha(src.parent/'a1-idle-review'/name) for name in ('render.py','worker_skin.py','front_skin.py','guard.py')}
            cfg['views']['front']=dict(of,input=m,camera_sha256=rr['inputs'][1],video_sha256=rr['output_sha256'],framing=f,renderer_sha256=renderer);by[k]['front_video_sha256']=rr['output_sha256']
            for name in ('input.json','render.json','framing.json','extrinsics.npz','video-check.json','pair.mp4'):
                install(dr/name,out/'review/front'/k/name)
                if name!='pair.mp4':patches[k+'/views/front/'+name]=dr/name
        by[k]['views']=list(cfg['views'])
        by[k]['withheld']=list(dict.fromkeys(release[k].get('kinematic_reasons',[])+release[k].get('visibility_reasons',[])+reasons))
        write(dest/'config.json',cfg);patches[k+'/config.json']=dest/'config.json'
    write(out/'release.json',release);patches['release.json']=out/'release.json'
    if final:
        index['view_count']=sum(len(r['views']) for r in index['tasks'])
        write(area/'index.json',index);patches['index.json']=area/'index.json'
        for name in ('official.py','fixtures.py','front.py','publish.py','contact_view.py','review.py'):patches['code/a1-camera-release/'+name]=src/name
        patches['official-camera.json']=area/'official-camera.json';patches['table-geometries.json']=area/'tables.json';patches['official-contact-visibility.json']=area/'contact-visibility.json'
        for group,names in {'a1-recorded-camera':['plan.py','publish.py','viewer.html','check-viewer.cjs'],'a1-front-review':['check_video.py','check-front.cjs']}.items():
            for name in names:patches['code/'+group+'/'+name]=src.parent/group/name
        archive=area/'worker-release.zip'
        with zipfile.ZipFile(base/'worker-release.zip') as prior,zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for info in prior.infolist():
                if info.filename in patches:continue
                path=info.filename.split('/')
                if len(path)>3 and path[1]=='views' and path[0] in proof and (path[2] not in ('front',proof[path[0]]['recorded_view']) or (path[2]=='front' and path[0] in absent)):continue
                z.writestr(info,prior.read(info))
            for name,p in patches.items():z.write(p,name)
        with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    env=dict(os.environ,A1_JOINT_ROOT=str(out),NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
    gen=src.parent/'a1-recorded-camera';subprocess.run([sys.executable,gen/'publish.py','--joint-review','--joint-staging','--html-only'],env=env,check=True)
    page=out/'机械臂与人手对照.html';subprocess.run(['node',gen/'check-viewer.cjs',page],env=env,check=True)
    if final:
        subprocess.run(['node',src.parent/'a1-front-review/check-front.cjs',page],env=env,check=True);install(archive,ARCHIVE)
    install(page,PAGE)
    if final:write(ART/'a1-current-worker-release.json',dict(directory=str(out.relative_to(ART))))
    if final:
        for k in proof:install(out/'final'/k/'config.json',src.parent/'a1-slim/configs'/(k+'.json'))
    print('Installed',label,flush=True)
if __name__=='__main__':publish('--final' in sys.argv)

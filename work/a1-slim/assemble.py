"""Assemble an immutable per-task release; validate all views before replacing the Downloads files."""
import os, json, sys, shutil, zipfile, hashlib, subprocess, base64, re
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ART=Path.home()/'Documents/Codex/artifacts'
STORE=ART/'a1-slim-20261124'
RELEASE=STORE/'release'
RECORDED=ART/'a1-recorded-camera'
OLD=ART/'a1-grasp-side/release'
D=Path.home()/'Downloads'
PAGE=D/'InternData-A1-A基础操作-机械臂与人手对照.html'
ARCHIVE=D/'InternData-A1-90项Worker关节重规划.zip'
RUN='/mnt/data/pengjiaqi/egoengine-workspace/run'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);u=p.with_suffix(p.suffix+'.tmp');u.write_text(json.dumps(v,ensure_ascii=False,indent=1));os.replace(u,p)
def install(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);t=dst.with_suffix(dst.suffix+'.tmp');shutil.copyfile(src,t);os.replace(t,dst)
def copy_branch(src,dst):
    for p in src.rglob('*'):
        if p.is_file():install(p,dst/p.relative_to(src))
def prepare():
    if not RELEASE.exists():shutil.copytree(OLD,RELEASE,copy_function=os.link,ignore=shutil.ignore_patterns('*.html'))
    copy_branch(STORE/'held/review',RELEASE/'review')
    release=read(OLD/'release.json');vis=read(OLD/'visibility.json');hum=read(OLD/'humeral.json')
    fresh=STORE/'new'
    assert len(list((fresh/'final').glob('*/worker.npz')))==4
    for f in (fresh/'final').iterdir():
        k=f.name;pub=read(f/'publication.json')
        for name,x in [('humeral',hum),('visibility',vis),('release',release)]:x[k]=pub[name]
        copy_branch(f,RELEASE/'final'/k)
    copy_branch(fresh/'review',RELEASE/'review')
    for name,x in [('humeral',hum),('visibility',vis),('release',release)]:write(RELEASE/(name+'.json'),x)
    before=read(RELEASE/'before.json');body=read(RECORDED/'body-view.json')
    for k,record in release.items():
        folder=RELEASE/'final'/k;d=read(STORE/'provenance'/k/'config.json')
        ck=read(folder/'check.json');qa=read(folder/'verify.json');assert sha(folder/'worker.npz')==ck['sha256']==record['worker']==qa['worker']
        assert d['matched_motion_path'].endswith('/'+k);assert d['source_sha256']==ck['source_sha256']
        views={}
        for v in ['tasks','aligned','eyes','overview','detail']:
            view=RELEASE/'review'/v/k
            if not (view/'render.json').exists():continue
            receipt=read(view/'render.json');m=read(view/'input.json')
            if receipt['inputs'][0]!=record['worker']:continue
            assert sha(view/'pair.mp4')==receipt['output_sha256'] and sha(view/'extrinsics.npz')==receipt['inputs'][1] and m['frames']==ck['frames']==receipt['frames']
            views[v]=dict(input=m,camera_sha256=receipt['inputs'][1],stage_sha256=receipt['inputs'][2],robot_sha256=receipt['inputs'][3],video_sha256=receipt['output_sha256'],frames=receipt['frames'])
        default='aligned' if body[k]['full_body'] else 'tasks'
        assert default in views
        method=d['matched_motion_path'];family=('a1-slim' if k.startswith(('insert_the_markpen','insert_the_flower')) else method.split('/')[0])
        d.update(schema=1,original_run=RUN,default_view=default,views=views,rig='Reallusion Worker native skeleton',simulator='Isaac Sim 4.1',motion={'file':'worker.npz','sha256':record['worker'],'source_sha256':ck['source_sha256'],'joint_names_and_bounds':'rig.json','native_axis_limits_and_measurements':'axes.json'},solver=dict(code_directory='code/'+family,method=ck.get('method'),selected_checkpoint=method,contact_events=d['interaction_windows']),validation=record)
        if (folder/'pinch.json').exists():
            d['solver'].update(parameters=read(folder/'pinch.json'),regenerate=read(folder/'recipe.json')['steps'],selected_parameters='pinch.json',seed_archive='solver-seed.npz')
            d['quality']=dict(contact=read(folder/'shaft-check.json'),surface=read(folder/'clearance.json'))
        d['replay_command']=f'python3 replay.py {k} --run <egoengine-workspace/run> --out <output-folder>'
        write(folder/'config.json',d);write(HERE/'configs'/f'{k}.json',d)
    write(STORE/'rig.json',dict(joint_names=before['joints'],bounds=before['limits'],units=['bind angle degrees','degrees per 1/30 s','degrees per 0.5 s']))
def archive():
    src=STORE/'worker-release.zip';subprocess.run([sys.executable,HERE.parent/'a1-joint-replan/package.py','--root',RELEASE,'--output',src],check=True)
    with zipfile.ZipFile(src,'a',compression=zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        z.write(HERE/'replay.py','replay.py');z.write(HERE/'resolve.py','resolve.py');z.write(HERE/'rerun_solver.py','rerun_solver.py');z.write(STORE/'rig.json','rig.json');z.write(HERE/'reproduction.txt','复现说明.txt')
        for f in (STORE/'evidence').rglob('*'):
            if f.is_file() and '__pycache__' not in f.parts:z.write(f,'code/'+str(f.relative_to(STORE/'evidence')))
        for folder in (RELEASE/'final').iterdir():
            k=folder.name;cfg=read(folder/'config.json');z.write(folder/'config.json',k+'/config.json');z.write(STORE/'provenance'/k/'ik-parameters.npz',k+'/ik-parameters.npz')
            for v in cfg['views']:z.write(RELEASE/'review'/v/k/'extrinsics.npz',f'{k}/views/{v}/extrinsics.npz')
            if (folder/'pinch.json').exists():
                for n in ('pinch.json','shaft-check.json','contacts-by-frame.npz','clearance.json','recipe.json'):z.write(folder/n,k+'/'+n)
                for f in (folder/'solver-input').iterdir():z.write(f,k+'/solver-input/'+f.name)
                seed=OLD/'final'/k/'worker.npz';assert sha(seed)==cfg['solver']['parameters']['source_worker_sha256'];z.write(seed,k+'/solver-seed.npz')
    with zipfile.ZipFile(src) as z:
        assert not z.testzip();assert len([p for p in z.namelist() if p.count('/')==1 and p.endswith('/config.json')])==90
        for f in (RELEASE/'final').iterdir():
            assert hashlib.sha256(z.read(f.name+'/worker.npz')).hexdigest()==read(f/'config.json')['motion']['sha256']
def publish():
    env=dict(os.environ,A1_JOINT_ROOT=str(RELEASE),NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
    subprocess.run([sys.executable,HERE.parent/'a1-recorded-camera/publish.py','--joint-review','--joint-staging','--html-only'],env=env,check=True)
    html=RELEASE/'机械臂与人手对照.html'
    def media(p):return {k.decode():hashlib.sha256(v).hexdigest() for k,v in re.findall(rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]*)</script>',p.read_bytes())}
    old=media(OLD/'机械臂与人手对照.html');new=media(html);modified={k for k in old if new.get(k)!=old[k]}
    assert set(old)<=set(new) and len(new)-len(old)==23 and modified=={p.name for p in (STORE/'new/final').iterdir()}
    subprocess.run(['node',HERE.parent/'a1-recorded-camera/check-viewer.cjs',html],env=env,check=True)
    install(STORE/'worker-release.zip',ARCHIVE);install(html,PAGE)
    write(ART/'a1-current-worker-release.json',{'directory':str(RELEASE.relative_to(ART))})
    print('Published',len(new),'streams;',len(list((HERE/'configs').glob('*.json'))),'task configs')
if __name__=='__main__':prepare();archive();publish()

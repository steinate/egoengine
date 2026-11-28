"""Publish the fixture-matched 1l1r replay together with its calibrated inputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'a1-slim'))
from assemble import ART, PAGE, ARCHIVE, install, read, sha, write

key = 'sort_the_rubbish_1l1r'
store = ART / 'a1-rubbish-fixtures'
base = ART / 'a1-microwave-family'
release = store / 'release'
src = store / 'tasks' / key

def media(page):
    clips = re.findall(rb'id="media-([^"]+)">([^<]+)</script>', page.read_bytes())
    return {name.decode(): hashlib.sha256(data).digest() for name, data in clips}

def main():
    if not release.exists():
        shutil.copytree(base / 'release', release, copy_function=os.link,
                        ignore=shutil.ignore_patterns('*.html'))
    target = release / 'final' / key
    cfg = read(base / 'release/final' / key / 'config.json')
    view = cfg['views']['tasks']
    fixture = read(src / 'fixture-correction.json')
    result = read(src / 'render.json')
    m = read(src / 'input.json')
    assert fixture['previous_stage_sha256'] == view['stage_sha256']
    assert result['inputs'] == [cfg['motion']['sha256'],view['camera_sha256'],
                                fixture['stage_sha256'],view['robot_sha256']]
    assert sha(src/'pair.mp4') == result['output_sha256']
    assert sha(src/'extrinsics.npz') == view['camera_sha256']
    assert result['frames'] == m['frames'] == view['frames'] == fixture['frames']
    assert result['max_pts_error_s'] < .001 and result['max_camera_matrix_error'] < 1e-7
    assert set(fixture['object_world_transform_errors'].values()) == {0.0}
    cfg['source_scene'] = m['stage']
    cfg['scene_inputs'] = fixture['source_files'] + list(fixture['assets'].values())
    cfg['assets']['fixture_correction'] = fixture
    cfg['assets']['appearance'] = 'Episode-specific randomized table texture and lighting are unverified.'
    view.update(input=m,stage_sha256=fixture['stage_sha256'],video_sha256=result['output_sha256'])
    write(target/'config.json',cfg)
    install(src/'fixture-correction.json',target/'fixture-correction.json')
    for name in ('input.json','extrinsics.npz','render.json','pair.mp4'):
        install(src/name,release/'review/tasks'/key/name)

    source_zip = base/'worker-release.zip'
    archive = store/'worker-release.zip'
    with zipfile.ZipFile(source_zip) as source, zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as out:
        index=json.loads(source.read('index.json'))
        next(x for x in index['tasks'] if x['key']==key)['source_scene']=cfg['source_scene']
        for entry in source.infolist():
            if entry.filename not in ('index.json',key+'/config.json',key+'/fixture-correction.json'):
                out.writestr(entry,source.read(entry))
        out.writestr('index.json',json.dumps(index,ensure_ascii=False))
        for name in ('config.json','fixture-correction.json'):
            out.write(target/name,key+'/'+name)
    with zipfile.ZipFile(archive) as saved:
        assert saved.testzip() is None and json.loads(saved.read(key+'/config.json')) == cfg
    generator=here.parent/'a1-recorded-camera'
    env=dict(os.environ,A1_JOINT_ROOT=str(release),NODE_PATH=str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
    subprocess.run([sys.executable,generator/'publish.py','--joint-review','--joint-staging','--html-only'],env=env,check=True)
    page=release/'机械臂与人手对照.html'
    current,prior=media(page),media(base/'release'/page.name)
    assert current.keys()==prior.keys() and {k for k in current if current[k]!=prior[k]}=={key}
    subprocess.run(['node',generator/'check-viewer.cjs',page],env=env,check=True)
    install(archive,ARCHIVE)
    install(page,PAGE)
    install(target/'config.json',here.parent/'a1-slim/configs'/(key+'.json'))
    write(ART/'a1-current-worker-release.json',{'directory':str(release.relative_to(ART))})

if __name__=='__main__':
    main()

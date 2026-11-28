"""Run existing Isaac/Worker producers for missing, source-matched episodes on ego-data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path('/mnt/data/pengjiaqi/egoengine-workspace/run')


def read(path):
    return json.loads(path.read_bytes())


def run(command):
    subprocess.run([str(x) for x in command],check=True,cwd=ROOT)


def render_if_prepared(item):
    key=item['key']
    if not key.replace('_','').isalnum():
        raise ValueError(key)
    if item['category']=='articulation_tasks':
        pipeline=ROOT/'a1-articulation'
        work=pipeline/key
        if not (work/'source.json').is_file() or not (work/'trajectory.npz').is_file():
            return '缺少已配对的关节机构 trajectory.npz 或 source.json'
        source=read(work/'source.json')
        table=Path(source['table'])
        if not table.is_file() or not (table.parent/'index.json').is_file():
            return '缺少发布 episode 表或其归档索引'
        ref=read(table.parent/'index.json')
        if ref.get('archive') not in item['archives'] or ref.get('revision')!=item['revision']:
            return '任务目录与发布归档或 revision 不一致'
        if not (work/'render.json').is_file():
            for name,output in [('fit.py','fit.json'),('track.py','tracking.json')]:
                if not (work/output).is_file():
                    run(['bash',ROOT/'a1-coverage/audit_python.sh',pipeline/name,key])
            scene=ROOT/'a1-five-replays'/('art_'+key)
            if not (scene/'scene-check.json').is_file():
                run(['bash',ROOT/'a1-coverage/audit_python.sh',pipeline/'assemble.py',key])
            if not (work/'worker.npz').is_file() or not (work/'retarget.json').is_file():
                run(['bash',ROOT/'human41/usd_python.sh',pipeline/'solve_native.py',key])
            run(['bash',ROOT/'run_env41.sh',pipeline/'render_native.py',key])
    else:
        # Some prepared runs use short tags, e.g. "ham". Resolve the episode via provenance.
        scenes=ROOT/'a1-five-replays'
        candidates=[]
        for path in sorted(scenes.glob('*/release-provenance.json')):
            info=read(path)
            if info.get('archive') in item['archives'] and info.get('revision')==item['revision']:
                candidates.append(path.parent)
        if not candidates:
            return '需从匹配的原始记录还原同一 episode 的场景和物体资产'
        scene=candidates[0]
        if not (scene/'trajectory.npz').is_file():
            return '缺少已配对的逐帧物体轨迹'
        pipeline=ROOT/'a1-coverage'
        work=pipeline/scene.name
        run(['bash',pipeline/'process.sh',scene.name])
    clip=work/'ego.mp4'; metadata=work/'render.json'
    if not clip.is_file() or not metadata.is_file():
        return '渲染器未生成完整视频'
    r=read(metadata)
    if not r.get('fixed_eye') or not r.get('frames') or r.get('max_object_matrix_error',1)>1e-5:
        return '渲染结果待核对相机、帧数与物体矩阵'
    return {'clip':str(clip),'report':str(metadata),'frames':r['frames'],'status':'已生成，待读回验证'}


if __name__=='__main__':
    if '--remote' in sys.argv:
        # Caller supplies only the uncovered rows from the current release ledger.
        for item in json.load(sys.stdin):
            try: result=render_if_prepared(item)
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as err: result=str(err)
            print(json.dumps({'key':item['key'],'result':result},ensure_ascii=False),flush=True)
    else:
        dest=Path.home()/'Downloads/InternData-A1-按发布任务配对/逐任务检阅'
        rows=[r for r in read(dest/'发布任务核对.json')['sim'] if r['status']=='待生成']
        import shlex
        cmd='python3 -c '+shlex.quote(Path(__file__).read_text())+' --remote'
        run_result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','ego-data',cmd],
                                  input=json.dumps(rows).encode(),stdout=subprocess.PIPE)
        if run_result.stdout:
            (dest/'本次补跑记录.jsonl').write_bytes(run_result.stdout)
        sys.exit(run_result.returncode)

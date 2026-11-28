"""Re-render a released native skeleton in an existing InternData-A1 Isaac Sim 4.1 workspace."""
import argparse,hashlib,json,shutil,subprocess
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',required=True);p.add_argument('--run-root',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--check-only',action='store_true');p.add_argument('--mount',action='append',default=[],metavar='FROM=TO')
    p.add_argument('--verify-saved-ik',type=Path,metavar='BASELINE_WORKER',help='Reconstruct all changed native joint matrices from the exported task solution')
    a=p.parse_args();bundle=Path(__file__).resolve().parent;entries=json.loads((bundle/'index.json').read_text());row=next(r for r in entries if r['key']==a.task)
    folder=bundle/'tasks'/row['key'];c=json.loads((folder/'config.json').read_text());run=a.run_root.resolve();old=c['original_run'].rstrip('/')
    mounts=[(old,str(run))]+[tuple(s.split('=',1)) for s in a.mount];mounts.sort(key=lambda p:-len(p[0]))
    def translate(s):
        if isinstance(s,dict):return {k:translate(v) for k,v in s.items()}
        if isinstance(s,list):return [translate(v) for v in s]
        if isinstance(s,str):
            for pre,new in mounts:
                if s==pre or s.startswith(pre+'/'):return new+s[len(pre):]
        return s
    motion=folder/'worker.npz'
    if digest(motion)!=c['motion']['sha256']:raise ValueError('Worker checksum')
    if a.verify_saved_ik:
        import numpy as np
        recipe=c.get('refit',{}).get('saved_joint_solution')
        if not recipe:raise ValueError('This task uses its original skeleton')
        patch=folder/recipe['file']
        if digest(patch)!=recipe['sha256'] or digest(a.verify_saved_ik)!=recipe['source_worker_sha256']:raise ValueError('Saved IK input checksum')
        with np.load(patch) as delta,np.load(a.verify_saved_ik) as base,np.load(motion) as reference:
            poses=base['local'];poses[:,delta['joint_indices']]=delta['local']
            if hashlib.sha256(poses.tobytes()).hexdigest()!=recipe['local_matrix_sha256'] or not np.array_equal(poses,reference['local']):raise ValueError('Reconstructed IK mismatch')
    for item in c.get('scene_inputs',[]):
        pf=Path(translate(item['path']))
        if digest(pf)!=item['sha256']:raise ValueError('Scene trajectory checksum '+str(pf))
    dest=(a.output or run/'a1-refit-replay').resolve()/row['key'];dirs=[]
    for v in (row['recorded_view'],'front'):
        info=c['views'][v];cal=folder/v/'extrinsics.npz';meta=translate(info['input']);meta.update(worker=str(motion),worker_sha256=c['motion']['sha256'])
        for f,expected in [(cal,info['camera_sha256']),(Path(meta['stage']),info['stage_sha256']),(Path(meta['robot']),info['robot_sha256'])]:
            if digest(f)!=expected:raise ValueError('Input checksum '+str(f))
        for f,expected in info.get('renderer_sha256',{}).items():
            if '/' not in f and digest(run/'a1-camera-release'/f)!=expected:raise ValueError('Renderer checksum '+f)
        if a.check_only:continue
        d=dest/v;d.mkdir(parents=True,exist_ok=True);shutil.copy2(cal,d/'extrinsics.npz')
        (d/'input.json').write_text(json.dumps(meta,ensure_ascii=False));dirs.append(d)
    if dirs:subprocess.run(['bash',run/'run_env41.sh',run/'a1-camera-release/render.py',*dirs],check=True)
    for d in dirs:
        rr=json.loads((d/'render.json').read_text())
        assert rr['inputs'][0]==c['motion']['sha256'] and rr['frames']==row['frames'] and rr['max_camera_matrix_error']<1e-7 and rr['max_pts_error_s']<.001
    print(row['key'], 'inputs verified' if a.check_only else 'render verified')
if __name__=='__main__':main()

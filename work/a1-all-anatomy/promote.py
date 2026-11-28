"""Freeze the best contact fit that passes the same bilateral, joint and motion checks."""
from sequence_contact import *
from shutil import copy2
import tarfile,subprocess
from prepare import remote
if __name__=='__main__':
    accepted=[];reject=[];layer=sys.argv[1] if len(sys.argv)>1 else 'release';assert layer in ('release','posture');candidates=OUTPUT if layer=='release' else dest/'torso-candidates'
    for r in read(dest/'index.json'):
        k=r['key'];p=dest/k;cand=candidates/k
        if not (cand/'analysis.json').exists():continue
        z=np.load(cand/'worker.npz');x=z['local'];g=fk(x,parents,z['world_transform']);cc=read(cand/'analysis.json');sha=hashlib.sha256((cand/'worker.npz').read_bytes()).hexdigest();assert sha==cc['worker_sha256']
        valid=True
        for s in 'LR':
            ids=finger_bones(s);th=ids[0];rel=tr(rest[th,:3,:3])@x[:,th,:3,:3];a=deg(np.linalg.norm(matrot(rel),axis=2))
            mcp=ids[1:,0];rel=tr(rest[mcp,:3,:3])@x[:,mcp,:3,:3];spread=deg(np.arctan2(-rel[:,:,1,2],rel[:,:,2,2]));limits0,bad=limits(x,g,s)
            if np.any(a>np.array([68,55,65])+.08) or np.max(abs(spread))>10.08 or bad.any() or limits0['肘横移']['max']>8:valid=False
        if not valid:reject.append(k);continue
        original=p/'anatomy-first';original.mkdir(exist_ok=True)
        for nm in ('worker.npz','analysis.json','bilateral.json'):
            if not (original/nm).exists():copy2(p/nm,original/nm)
            copy2(cand/nm,p/nm)
        accepted.append(k)
    tar=dest/(layer+'-updates.tar')
    with tarfile.open(tar,'w') as stream:
        stream.add(dest/'index.json','index.json')
        for k in accepted:
            r=read(dest/k/'task.json')
            for nm in ['worker.npz','analysis.json']+[v+'/'+f for v in (r['recorded_view'],'front') for f in ['source.json','extrinsics.npz']]:stream.add(dest/k/nm,k+'/'+nm)
    (dest/(layer+'-keys.json')).write_text(json.dumps(accepted))
    with tar.open('rb') as f:subprocess.run(['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun','mkdir -p '+remote+'/'+layer+' && cd '+remote+'/'+layer+' && tar xf -'],stdin=f,check=True)
    print('upload',len(accepted),'rejected additional fits',reject,flush=True)

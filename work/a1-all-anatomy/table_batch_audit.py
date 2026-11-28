"""All-frame conservative native-arm screening against actual table components.

This writes diagnostic receipts only. A component box may overestimate a
curved/rotated surface: triangle-distance verification is required before
declaring penetration or accepting a repaired candidate.
"""
from precision_motion import *
from torso_fit import cloud
from native_table import NativeTable
from candidate_provenance import file_receipt
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def audit(key):
    root=dest/'affordance-review';source=dest/key/'worker.npz'
    cfgpath=root/'configs'/(key+'.json');cfg=read(cfgpath)
    assert key not in read(root/'human-approval.json')
    assert file_receipt(source)['sha256']==cfg['parent_worker_sha256']
    if not (root/key/'table-probe.json').exists():
        print(key,'MISSING_GEOMETRY',flush=True)
        return dict(task=key,status='missing_actual_support_geometry',max_proxy_depth_mm=None,candidate_frames=[])
    previous=root/key/'source-table-screen.json'
    code_sha=file_receipt(Path(__file__))['sha256']
    if previous.exists():
        cached=read(previous)
        if (cached.get('solver_sha256')==code_sha and cached.get('source_worker')==file_receipt(source)
                and cached.get('table')==file_receipt(root/key/'table-probe.json')):
            return dict(task=key,max_proxy_depth_mm=max(-v['min_mm'] for v in cached['sides'].values()),
                candidate_frames=sorted(set(f for v in cached['sides'].values() for f in v['below_minus_4mm_frames'])),
                diagnostic_receipt=str(previous),status=cached['status'])
    row=read(dest/key/'task.json');normalize_events(row);z=np.load(source)
    G=fk(z['local'],parents,z['world_transform']);table=NativeTable(key)
    result=dict(task=key,source_worker=file_receipt(source),table=file_receipt(root/key/'table-probe.json'),
        status='conservative_component_screen_requires_triangle_verification',solver_sha256=code_sha,sides={})
    for side in 'LR':
        signed=[]
        for frames in np.array_split(np.arange(len(G)),max(1,len(G)//24)):
            signed.extend(table.query(cloud(G[frames],side,1)).min(1)*1000)
        signed=np.asarray(signed);active=np.zeros(len(G),bool)
        for e in row['events']:
            if e['side'][0].upper()==side:active[e['start']:e['end_exclusive']]=True
        result['sides'][side]=dict(min_mm=float(signed.min()),worst_frame=int(signed.argmin()),
            below_minus_1mm_frames=np.flatnonzero(signed< -1).tolist(),
            below_minus_4mm_frames=np.flatnonzero(signed< -4).tolist(),
            interacting_frames_below_minus_4mm=np.flatnonzero((signed< -4)&active).tolist(),
            signed_min_mm=np.round(signed,4).tolist())
    path=root/key/'source-table-screen.json';path.write_text(json.dumps(result,indent=2))
    cfg['scene_table_screen']=file_receipt(path)
    cfgpath.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    compact=dict(task=key,max_proxy_depth_mm=max(-v['min_mm'] for v in result['sides'].values()),
        candidate_frames=sorted(set(f for v in result['sides'].values() for f in v['below_minus_4mm_frames'])),
        diagnostic_receipt=str(path),status=result['status'])
    print(key,round(compact['max_proxy_depth_mm'],3),len(compact['candidate_frames']),flush=True)
    return compact


def main():
    root=dest/'affordance-review';approved=read(root/'human-approval.json')
    keys=[r['key'] for r in read(dest/'index.json') if r['key'] not in approved]
    for k,v in approved.items():assert file_receipt(dest/k/'worker.npz')['sha256']==v['worker_sha256']
    result=[]
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as pool:
        for row in pool.map(audit,keys):
            result.append(row)
            (root/'table-screen-index.json').write_text(json.dumps(result,indent=2))
    for k,v in approved.items():assert file_receipt(dest/k/'worker.npz')['sha256']==v['worker_sha256']
    print('TABLE_SCREEN_COMPLETE',len(result),'no animations or galleries modified',flush=True)


if __name__=='__main__':main()

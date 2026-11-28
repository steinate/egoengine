"""Measure the thumb rotation cone and MCP spread on the final saved native skeleton."""
from solve import *
def run(r):
    p=dest/r['key'];z=np.load(p/'worker.npz');x=z['local'];result={}
    for side in 'LR':
        ids=finger_bones(side);thumb=ids[0];rel=tr(rest[thumb,:3,:3])@x[:,thumb,:3,:3];rot=deg(np.linalg.norm(matrot(rel),axis=2))
        long=ids[1:,0];rel=tr(rest[long,:3,:3])@x[:,long,:3,:3]
        # For R_x(spread) R_z(flex), the third column depends only on spread.
        spread=deg(np.arctan2(-rel[:,:,1,2],rel[:,:,2,2]))
        result[side]=dict(thumb_max=rot.max(0).round(3).tolist(),thumb_bad_frames=int((rot>np.array([68,55,65])+.08).any(1).sum()),spread_max=np.max(abs(spread),axis=0).round(3).tolist(),spread_bad_frames=int((abs(spread)>10.08).any(1).sum()))
    (p/'native.json').write_text(json.dumps(dict(worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),sides=result)))
    return r['key'],[s for s in result if result[s]['thumb_bad_frames'] or result[s]['spread_bad_frames']]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for k,b in pool.map(run,read(dest/'index.json')):
            if b:print(k,b,flush=True)

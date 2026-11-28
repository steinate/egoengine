"""Rank opposite-face grips by a force-limited pickup from the recorded contact pose."""
from pad_probe import *
from concurrent.futures import ProcessPoolExecutor
import os
storage=A/'a1-slice-pinch';baseline=storage/'revision'
def task(arg):
    label,obj,c=arg; ev=dict(next(e for e in json.loads((baseline/'config.json').read_text())['slice_pinch']['events'] if e['object']==obj))
    h=np.load(A/'a1-renderpeople-sample/prior.npz');z=np.load(baseline/'worker.npz');C=np.load(storage/label/obj/'candidates.npz');side=ev['side'];b=ev['contact_frame'];d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/obj
    x=z['local'][b:b+75].copy();x[:,C['ids'].ravel(),:3,:3]=C['finger_R'][c].reshape(15,3,3);g=fk(x,h['parents'],z['world_transform']);wr=[s.split('/')[-1] for s in h['names']].index(side+'_Hand')
    T=np.load(d/'field.npz')['T'][b:b+75];m=np.eye(4);m[:3,:3]=C['wrist_R'][c];m[:3,3]=C['wrist_mm'][c]*.001;g=(T@m@np.linalg.inv(g[:,wr]))[:,None]@g
    ev.update(thumb_face_normal=C['signs'][c],distal_targets_mm=C['goals'][c])
    try:r=measure(z,d,ev,h,side,3.5,True,g)
    except (ValueError,RuntimeError) as e:r={'passed':False,'reason':str(e)}
    return label,obj,c,r
if __name__=='__main__':
    labels=sys.argv[1:];jobs=[(label,obj,c) for label in labels for obj in ('bread_0','cheese_0') if (storage/label/obj/'candidates.npz').is_file() for c in range(len(np.load(storage/label/obj/'candidates.npz')['score']))];results=[]
    with ProcessPoolExecutor(4) as pool:
        for lab,obj,c,r in pool.map(task,jobs):
            results.append(dict(set=lab,object=obj,c=c,**r))
            if r['passed']:print(obj,c,r,flush=True)
    (storage/('rank-'+'-'.join(labels)+'.json')).write_text(json.dumps(results))

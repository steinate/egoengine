"""Trust-region search between the reviewed anatomical seed and the fitted contact pose."""
import sys
jobs=sys.argv[1:]
from plan import *
for k in jobs:
    c=context_for(k);d=HERE/k;C=dict(np.load(d/'bank.npz'));f=c['f'];Q=np.linalg.solve(c['O'][f],c['g0'][c['wr']]);old=c['z']['local'][f,c['js'],:3,:3]
    trial=[];seen=set()
    for a in [.80,.65,.50,.35,.22,.12]:
        for i in range(len(C['loss'])):
            D=old.transpose(0,1,3,2)@C['digits'][i];digits=old@R.from_rotvec(a*R.from_matrix(D.reshape(-1,3,3)).as_rotvec()).as_matrix().reshape(old.shape);wq=Q[:3,:3]@R.from_rotvec(a*R.from_matrix(Q[:3,:3].T@C['wrist'][i]).as_rotvec()).as_matrix();pos=(1-a)*Q[:3,3]*1000+a*C['pos'][i]
            trial.append(dict(digits=digits,wrist=wq,pos=pos,loss=C['loss'][i],parameters=[*C['parameters'][i],a],targets=C['targets'][i]))
    B={key:np.stack([r[key] for r in trial]) for key in trial[0]};np.savez_compressed(d/'blend.npz',**B)

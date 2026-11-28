"""Open the thumb web before closing it; check each interpolated hand against itself."""
from replay import *
from scipy.ndimage import gaussian_filter1d
def fix():
    out=folder/v/k;data=dict(np.load(out/'worker.npz'));x=data['local'].copy();cfg=read(out/'config.json');info={}
    for ev in cfg['slice_pinch']['events']:
        side=ev['side'];b=ev['contact_frame'];a=b-48;end=b-1;sk=skins[side];n=len(x)
        j=[names.index(side+'_'+q+str(i)) for q in DIGITS for i in (1,2,3)];w=np.zeros(n);w[a:end]=np.sin(np.pi*np.linspace(0,1,end-a))**2
        from itertools import product
        opts=[(0,0,0)]+list(product([0,.4,.8],[-16,14,-26,25],[-6,7,0]))
        orig=src/'worker.npz';baseline=np.load(orig)['local']
        for strength,thumb_shift,other_shift in opts:
            y=x.copy()
            if thumb_shift or other_shift:
                y[:,j,:3,:3]=baseline[:,j,:3,:3]
                for q,ix in enumerate([j[:3],j[3:]]):
                    shift=thumb_shift if q==0 else other_shift
                    begin=b-34+min(shift,0);endclose=b-2+min(shift,0) if shift<0 else b-2
                    if shift>0:begin+=shift
                    fingers(y,ix,x[b,ix,:3,:3],ease((grid-begin)/max(1,endclose-begin)))
            fingers(y,j,prior['rest'][j,:3,:3],w*strength);g=fk(y[b-72:b],prior['parents'],world)
            if not any(crossings(sk.points(m),sk,m,side) for m in g):
                x=y;info[side]=dict(rest_mix=strength,thumb_shift_frames=thumb_shift,other_shift_frames=other_shift);break
        else:raise RuntimeError('Unable to open '+side)
    data['local']=x;np.savez_compressed(out/'worker.npz',**data);cfg['worker_sha256']=sha(out/'worker.npz');cfg['slice_pinch'].update(approach_thumb_web_relaxation=info,approach_sha256=sha(__file__),roll_sha256=sha(here/'roll.py'));(out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(info)
if __name__=='__main__':fix()

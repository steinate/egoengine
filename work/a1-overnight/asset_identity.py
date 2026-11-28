"""Compare the released RGB views with every available native articulated CAD at its recorded base pose."""
import sys,json
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-articulation'))
from mechanism import D,root_series,render
from track import loadcache
def view(d,t,cam,f):
    src=Path(json.loads((d/'source.json').read_text())['video'])
    src=src if cam=='head' else src.parent.parent/('images.rgb.'+cam)/src.name
    video=cv2.VideoCapture(str(src));video.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=video.read();video.release()
    if not ok:return
    h,w=im.shape[:2];K=t['K_'+cam].copy();K[0]*=360/w;K[1]*=round(360*h/w)/h
    return cv2.resize(im,(360,round(360*h/w)),interpolation=cv2.INTER_AREA),K,t['camera2env_'+cam][f]
def label(im,text):
    a=im.copy();cv2.rectangle(a,(0,0),(a.shape[1],18),(18,18,18),-1);cv2.putText(a,text,(6,13),cv2.FONT_HERSHEY_SIMPLEX,.42,(240,240,240),1,cv2.LINE_AA);return a
def run(k):
    d=D/k;out=HERE/'asset_identity'/k;out.mkdir(parents=True,exist_ok=True)
    t=np.load(d/'trajectory.npz');roots=root_series(t,k);isdrawer='storagefurniture' in k;side='left' if 'left_arm' in k else 'right'
    bank=D/'meshes'/('storagefurniture_'+k.split('_')[-1] if isdrawer else 'hearth_'+k.split('_')[2])
    models=sorted(bank.glob('*-'+(k.split('_')[0] if isdrawer else 'rotate')+'.npz'));q=np.load(d/'q-tracked.npy')
    for f in [0,len(q)//2,len(q)-1]:
        for cam in ['head','hand_'+side]:
            entry=view(d,t,cam,f)
            if not entry:continue
            rgb,K,T=entry;h,w=rgb.shape[:2];cards=[label(rgb,'recorded '+cam+' '+str(f))]
            for path in models:
                m=loadcache(path);shade,mask,_=render(m,roots[f],K,T,q[f],w,h);base=np.full_like(rgb,228)
                base[mask>0]=cv2.cvtColor(shade,cv2.COLOR_GRAY2BGR)[mask>0]
                cards.append(label(base,path.stem))
            while len(cards)%4:cards.append(np.full_like(rgb,255))
            cv2.imwrite(str(out/(cam+'-'+str(f)+'.jpg')),np.vstack([np.hstack(cards[j:j+4]) for j in range(0,len(cards),4)]))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)

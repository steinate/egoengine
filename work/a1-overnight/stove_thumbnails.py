"""Compare the original asset preview renders, including surface markings, against the recorded source stove."""
from asset_identity import *
side='left';cards=[]
for p in sorted((D/'meshes'/('hearth_'+side)).glob('*.npz')):
    name=Path(str(np.load(p)['asset'])).with_name('instance.png');im=cv2.imread(str(name))
    if im is None:continue
    rr=cv2.resize(im,(240,192));cards.append(label(rr,p.stem))
while len(cards)%4:cards.append(np.full_like(cards[-1],240))
out=HERE/'stove_heldout';out.mkdir(exist_ok=True);cv2.imwrite(str(out/'original-previews.jpg'),np.vstack([np.hstack(cards[i:i+4]) for i in range(0,len(cards),4)]))

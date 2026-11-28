from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'a1-articulation'))
from joint_fit import *
key='push_the_storagefurniture_left_arm_middle';d=D/key;source=json.load(open(d/'source.json'));t=np.load(d/'trajectory.npz');roots=root_series(t,key);ex=t['camera2env_head']
cap=cv2.VideoCapture(source['video']);W,H=640,360;K=t['K_head'].copy();K[0]*=W/cap.get(3);K[1]*=H/cap.get(4)
def source_frame(f):
 cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok;return cv2.resize(im,(W,H))
def projection(m,q,frame=0):
 return render(m,roots[frame],K,ex[frame],q,W,H)
def overlay():
 sheets=[]
 for fn in sorted((D/'meshes/storagefurniture_middle').glob('*-push.npz')):
  m=loadcache(fn);row=[]
  for f,q in [(0,.32),(0,.12),(146,0)]:
   im=source_frame(f);rgb,mask,_=projection(m,q,f);im[cv2.Canny(rgb,20,40)>0]=[0,255,0];im[cv2.Canny((mask==2).astype('B')*255,20,40)>0]=[255,0,255];im=im[:275,:250];cv2.putText(im,fn.stem+' '+str(q),(4,17),0,.4,(0,0,255),1);row.append(im)
  sheets.append(np.hstack(row))
 cv2.imwrite(str(out/'over.jpg'),np.vstack(sheets))
if __name__=='__main__':overlay()

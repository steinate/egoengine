"""Prepare measured head and wrist views with the authored materials for candidate stove identification."""
from stove_heldout import *
from mechanism import mo
def inputs(k):
 side,_,_=marks[k];d=D/k;t=np.load(d/'trajectory.npz');rt=root_series(t,k);q=np.load(d/'q-tracked.npy');r=json.loads((HERE/'stove_match'/k/'landmarks.json').read_text());out=HERE/'stove_heldout/colour';out.mkdir(exist_ok=True);views=[]
 for cam,f in [('head',0),('hand_'+side,observ[side][0])]:
    rgb,K,C=view(d,t,cam,f);cv2.imwrite(str(out/(side+cam+'.jpg')),rgb);views.append(dict(name=cam,frame=f,root=rt[f].tolist(),T=C.tolist(),K=K.tolist(),w=rgb.shape[1],h=rgb.shape[0]))
 rows=[]
 for cand in sorted(r['candidates'],key=lambda v:v['rms']):
    m=loadcache(D/'meshes'/('hearth_'+side)/(cand['asset']+'.npz'));rows.append(dict(name=cand['asset'],asset=m['asset'],scale=m['scale']*cand['factor'],link=m['link'],link_ops=[(np.linalg.inv(m['parent'])@mo(m,q[cam['frame']])@m['base']).tolist() for cam in views]))
 (out/(side+'.json')).write_text(json.dumps(dict(views=views,rows=rows)))
if __name__=='__main__':
 for k in marks:inputs(k)

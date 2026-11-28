"""Reuse the collision-free spread from a reviewed rim fit across measured native face locations."""
from physics_rank import *
from scipy.spatial.transform import Rotation
def generate():
    obj='bread_0';C=np.load(storage/'rim'/obj/'candidates.npz');ev=next(e for e in json.loads((baseline/'config.json').read_text())['slice_pinch']['events'] if e['object']==obj);d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/obj;T,sd=field_data(d/'field.npz');h=np.load(A/'a1-renderpeople-sample/prior.npz');z=np.load(baseline/'worker.npz');sk=Skin(A/'a1-slender-grip/a1-slender-grip/skin-L.npz',h,'L');b=ev['contact_frame'];g=fk(z['local'][b:b+1],h['parents'],z['world_transform'])[0];p=(sk.points(g)-T[b,:3,3]*1000)@T[b,:3,:3];sdfs=sd(p);orig=C['wrist_mm'][ev['chosen']];axis=np.array(ev['thumb_face_normal']);tg=np.array(ev['distal_targets_mm']);m=tg.mean(0);inward=-m+axis*(m@axis);inward/=np.linalg.norm(inward);tan=np.cross(axis,inward);X=[]
    for angle in [-36,-20,0,20,36]:
        r=Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix()
        for a in [5,11,17,24,30,36]:
            for t in [-20,-10,0,10,20]:
                for depth in [-1.2,0,1.2]:
                    delta=a*inward+t*tan+depth*axis
                    V=(p-m)@r.T+m+delta;ds=sd(V)
                    if ds.min()<-3.8:continue
                    patch=[]
                    for i,ids in enumerate(sk.tip):
                        qq=V[ids[np.abs(ds[ids])<3.5]];nn=sd(qq+axis*.5)-sd(qq-axis*.5)
                        patch.append(int((nn*(1 if i==0 else -1)>.4).sum()))
                    if min(patch)<4:continue
                    ci=ev['chosen'];X.append(dict(score=float(max(0,-ds.min())*8-0.2*a-.15*min(20,min(patch))),goals=(tg-m)@r.T+m+delta,wrist_mm=r@(orig-m)+m+delta,wrist_R=r@C['wrist_R'][ci],signs=axis,params=[angle,a,t,depth],finger_R=C['finger_R'][ci]))
    X.sort(key=lambda x:x['score']);X=X[:100];dest=storage/'shift'/obj;dest.mkdir(parents=True,exist_ok=True);print('valid',len(X));np.savez_compressed(dest/'candidates.npz',**{n:np.stack([x[n] for x in X]) for n in X[0]},ids=C['ids'])
if __name__=='__main__':generate()

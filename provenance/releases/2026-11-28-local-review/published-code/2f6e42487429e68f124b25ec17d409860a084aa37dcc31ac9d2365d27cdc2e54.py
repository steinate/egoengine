"""Release each slice under gravity. Only the fifteen native finger proxies receive forces."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
work=Path(__file__).resolve().parents[1];sys.path.extend([str(work/'a1-basic-review/quality'),str(work/'a1-slender-grip')])
from dynamic_passive import simulate
from audit import Skin,DIGITS,fk
A=Path.home()/'Documents/Codex/artifacts';key='pick_ham_sandwich_on_conveyor'
def test(motion):
    h=np.load(A/'a1-renderpeople-sample/prior.npz');z=np.load(motion)
    g=fk(z['local'],h['parents'],z['world_transform']);out={}
    for obj,side,b,mass in [('cheese_0','R',440,.025),('bread_0','L',751,.035)]:
        d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/obj;T=np.load(d/'field.npz')['T'][b:b+65]
        verts=np.load(d/'tri.npz')['tri'].reshape(-1,3);hull=ConvexHull(verts);P=verts[hull.vertices]
        probe=dict(T=T,b=0,e=len(T),mass=mass,obj_0=P)
        sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+side+'.npz'),h,side)
        p=np.stack([sk.points(G)*.001 for G in g[b:b+len(T)]]);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
        for dig in DIGITS:
            for i in [1,2,3]:
                bone=side+'_'+dig+str(i);j=sk.names.index(bone)
                points=p[:,dom==j];cen=points.mean(1);v=points-cen[:,None];base=v[0]
                u,_,vh=np.linalg.svd(base.T@v);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
                probe['after_g_'+bone]=base[ConvexHull(base).vertices];probe['after_pos_'+bone]=cen;probe['after_rot_'+bone]=(u@vh).transpose(0,2,1)
        axis=np.linalg.svd(np.cov(P.T))[0][:,-1]
        n=T[:,:3,:3]@axis
        thumb=probe['after_pos_'+side+'_Thumb3'];other=probe['after_pos_'+side+'_Index3']
        if (thumb[0]-other[0])@n[0]<0:n=-n
        # Controlled finger flexion is approximated by an inward compliance target along the fitted grip axis.
        # This target follows the solved wrist; no object pose feedback or object actuation is used.
        W=g[b:b+len(T),sk.names.index(side+'_Hand'),:3,:3];n=W@(W[0].T@n[0])
        variants={}
        for bias in [1.5,3,5]:
            pressed=dict(probe)
            for bone in DIGITS:
                for i in [1,2,3]:
                    pkey='after_pos_'+side+'_'+bone+str(i)
                    pressed[pkey]=probe[pkey]+(1 if bone!='Thumb' else -1)*bias*.001*n*(i/3)**2
            variants[str(bias)]=simulate(pressed,stage='hold')
        out[obj]=dict(compliance_targets_mm=variants,frames=[b,b+len(T)-1],mass_kg=mass,friction=.65,free=simulate(probe,stage='hold'),no_hand=simulate(probe,stage='hold',variant='none'))
    return dict(motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),assumptions='rigid convex hulls, no moving support or object driver; force-limited phalanges',events=out)
if __name__=='__main__':
    path=Path(sys.argv[1]);res=test(path);path.with_suffix('.passive.json').write_text(json.dumps(res,indent=2));print(json.dumps(res))

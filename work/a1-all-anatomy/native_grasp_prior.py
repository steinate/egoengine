"""Build a bilateral native pose initializer, without object/world coordinates.

This is only an initialization for a fresh geometry fit, never a reusable
episode trajectory or evidence that a grasp will support an object.
"""
from precision_contact import *


def build(key,filename):
    c=Precision(key,0);assert c.s=='R'
    path=dest/'affordance-review'/key/filename;z=np.load(path)
    assert z['cross']==0 and z['palm_cross']==0
    shape=z['shape'];local=rest.copy();local[c.ids,:3,:3]=shape
    G=fk(local[None],parents,np.eye(4))[0];B=fk(rest[None],parents,np.eye(4))[0]
    normal=unit(B[jids('R')[2],:3,3]-B[jids('L')[2],:3,3]);reflection=np.eye(3)-2*np.outer(normal,normal)
    reflected={}
    for r,l in zip([c.w,*c.ids.ravel()],[jids('L')[2],*finger_bones('L').ravel()]):
        convention=B[r,:3,:3].T@reflection@B[l,:3,:3]
        reflected[l]=reflection@G[r,:3,:3]@convention
    left=rest.copy()
    for l in finger_bones('L').ravel():left[l,:3,:3]=reflected[parents[l]].T@reflected[l]
    values={}
    for side,pose in [('R',local),('L',left)]:
        ids=finger_bones(side);f=angles(pose[None],rest,names,side)[0]
        delta=tr(rest[ids[1:,0],:3,:3])@pose[ids[1:,0],:3,:3]
        spread=deg(np.arctan2(delta[:,2,1],delta[:,1,1]))
        thumb=matrot(tr(rest[ids[0],:3,:3])@pose[ids[0],:3,:3])
        t=np.r_[np.zeros(6),thumb.ravel(),f.ravel(),spread]
        other=Precision(key,0);other.s=side;other.sk=skins[side];other.ids=ids;other.w=jids(side)[2];other.station=np.linalg.inv(B[other.w])@B
        _,_,check=other.shape(t)
        values[side]=dict(parameters=t.tolist(),digit_cross=int(hits_all(check[None],other.sk)[0]),palm_cross=int(palm_hits(check[None],other.sk)[0]))
        assert values[side]['digit_cross']==0 and values[side]['palm_cross']==0,values[side]
    result=dict(scope='native Worker bilateral precision-pinch initializer; refit geometry and validate every episode',
                rest_sha256=hashlib.sha256(rest.tobytes()).hexdigest(),
                source_candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_acceptance='static native self-contact and aperture checks only; no task acceptance',
                object_coordinates_stored=False,sides=values)
    output=Path(__file__).with_name('native-pinch-prior.json');output.write_text(json.dumps(result,indent=2));print(output)


if __name__=='__main__':build(*sys.argv[1:])

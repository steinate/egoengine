"""Transfer a dynamically verified power grasp to the other native hand and search symmetries of its actual target CAD."""
from carry_hand_search import *
from itertools import permutations,product
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy.optimize import minimize
V='overnight_yielding_pads';K='stack_the_boxes_left_right';D=ART/'homologous_grasp'/K
def load_scene(event):
    path=ART/'airborne'/V/K/str(event)/'probe.npz'
    return dict(np.load(path)),json.loads(path.with_name('meta.json').read_text())
def setup():
    dest,q0=load_scene(0);don,q2=load_scene(2);raw=source(K,V,q2['worker']);z=dict(np.load(raw));G=fk(z['local'],prior['parents'],z['world_transform']);gr=fk(prior['rest'][None],prior['parents'],np.eye(4))[0]
    assert json.loads((ART/'airborne'/V/K/'2/authored_mass.json').read_text())['trials']['0.65']['passed']
    u,v=[names.index(s+'_Upperarm') for s in 'RL'];axis=unit(gr[u,:3,3]-gr[v,:3,3]);F=np.eye(3)-2*np.outer(axis,axis)
    lr=[[names.index(s+'_'+b+str(j)) for b in DIGITS for j in (1,2,3)] for s in 'LR'];lw,rw=[names.index(s+'_Hand') for s in 'LR']
    def B(l,r):return gr[l,:3,:3].T@F@gr[r,:3,:3]
    mid=len(don['T'])//2;t=q2['frames'][0]+mid;A=np.linalg.solve(don['T'][mid],G[t,rw]);frot=np.stack([B(prior['parents'][l],prior['parents'][r])@z['local'][t,r,:3,:3]@B(l,r).T for l,r in zip(*lr)])
    original=q0['frames'][0];y=z['local'][original:original+1].copy();y[0,lr[0],:3,:3]=frot;gg=fk(y,prior['parents'],z['world_transform'])[0];sk=rig('L');local=(sk.points(gg)*.001-gg[lw,:3,3])@gg[lw,:3,:3];verts=np.concatenate([v for k,v in dest.items() if k.startswith('obj_')]);h=ConvexHull(verts);norm=h.equations[:,:3];offs=h.equations[:,3]
    # Keep a conservative, well-spaced supporting-plane set for screening, then simulate the untouched complete convex parts.
    _,ids=np.unique(np.rint(norm*7),axis=0,return_index=True);norm=norm[ids];offs=offs[ids];P0=np.unique(np.r_[np.arange(len(local))[::9],np.concatenate([j[::5] for j in sk.tip])]);ixs=[np.flatnonzero(np.isin(P0,j)) for j in sk.tip];sm=local[P0]
    z2=np.concatenate([v for k,v in don.items() if k.startswith('obj_')]);c2=(z2.min(0)+z2.max(0))*.5;c0=(verts.min(0)+verts.max(0))*.5
    gs=G[q0['frames'][0]:q0['frames'][1]];truth=dest['T'];dd=np.linalg.solve(truth,gs[:,lw]);ball=gs[:,names.index('L_Upperarm'),:3,3];rel=np.median(dd[:,:3,3],0);armspan=.5
    choices=[]
    for pm in permutations(range(3)):
        for flips in product([-1,1],repeat=3):
            S=np.eye(3)[list(pm)]@np.diag(flips)
            if np.linalg.det(S)>0:continue
            scale=np.ptp(verts,0)/np.maximum(abs(S)@np.ptp(z2,0),1e-9)
            Q=S@A[:3,:3]@B(lw,rw).T;t=c0+(S@(A[:3,3]-c2))*scale
            def check(par,details=False):
                rot=R.from_rotvec(par[3:]*.10).as_matrix();ori=rot@Q;origin=c0+rot@(t-c0)+par[:3]*.004
                p=sm@ori.T+origin;depth=1000*(p@norm.T+offs).max(1);gaps=np.sort(np.stack([np.sort(depth[j])[:3].mean() for j in ixs[1:]]))
                fit=13*(np.sort(depth[ixs[0]])[:3].mean()+.38)**2+9*(gaps[0]+.25)**2+8*(gaps[1]+.25)**2+1.5*(gaps[2]-.05)**2+25*max(0,-depth.min()-1.15)**2+.06*np.sum(par**2)
                reach=np.linalg.norm((truth[:,:3,:3]@origin[:,None])[:,:,0]+truth[:,:3,3]-ball,axis=1);turn=R.from_matrix(dd[len(dd)//2,:3,:3].T@ori).magnitude();fit+=1700*max(0,reach.max()-armspan)**2+.18*turn**2+2*np.linalg.norm(origin-rel)
                return (fit,ori,origin) if details else fit
            res=minimize(check,np.zeros(6),method='Powell',bounds=[(-2.7,2.7)]*3+[(-1.4,1.4)]*3,options={'maxiter':7,'xtol':.12,'ftol':.008})
            for v0 in [np.zeros(6),res.x]:
                fit,ori,org=check(v0,True);choices.append(dict(cost=fit,wrist_R=ori.tolist(),wrist_t=org.tolist(),finger_R=frot.tolist(),axes=S.tolist()))
    return dest,q0,z,choices,local,sk
def model_at(z,local,sk,pose,short=None):
    T=z['T'][:short];n=len(T);Q=np.asarray(pose['wrist_R']);p=np.asarray(pose['wrist_t']);material=local@Q.T+p
    dom=sk.bones[sk.coeff[:,:,3].argmax(1)];result={k:v for k,v in z.items() if k.startswith('obj_')};result.update(T=T,b=np.array(0),e=np.array(n),mass=np.array(.1),initial_object_twist=twist(T))
    for bone in ('Hand',*[d+str(i) for d in DIGITS for i in (1,2,3)]):
        pts=material[dom==names.index('L_'+bone)];center=pts.mean(0);ref=pts-center;name='L_'+bone
        result['after_g_'+name]=ref[ConvexHull(ref).vertices];result['after_pos_'+name]=(T[:,:3,:3]@center[:,None])[:,:,0]+T[:,:3,3];result['after_rot_'+name]=T[:,:3,:3].copy()
    return result
def task(p):
    path=D/'inputs.npz';z=dict(np.load(path));meta=json.loads((D/'poses.json').read_text());poses=meta['poses'];loc=z.pop('local');sk=rig('L');i,n,mu=p
    rec=module.simulate(model_at(z,loc,sk,poses[i],n),mu=mu,stage='hold');return i,rec
def main():
    D.mkdir(exist_ok=True,parents=True);z,meta,mot,poses,local,sk=setup();solution=D/'poses.json'
    solution.write_text(json.dumps(dict(parent=V,worker=meta['worker'],event=meta['event'],poses=poses)));np.savez_compressed(D/'inputs.npz',**dict(z,local=local))
    with ProcessPoolExecutor(3) as pool:
        screening=list(pool.map(task,[(i,30,.65) for i in range(len(poses))]));rank=sorted(screening,key=lambda pair:pair[1]['max_carry_error_mm']+.45*pair[1]['max_carry_rotation_deg']+.025*poses[pair[0]]['cost']);tests=[]
        for i in [ix for ix,r in rank[:10]]:
            n=len(z['T']);(i,r),(j,weak)=list(pool.map(task,[(i,n,.65),(i,n,.45)]));tests.append(dict(pose=i,nominal=r,weak=weak))
    tests.sort(key=lambda a:max(a['nominal']['max_carry_error_mm'],a['weak']['max_carry_error_mm'])+.5*max(a['nominal']['max_carry_rotation_deg'],a['weak']['max_carry_rotation_deg']));best=tests[0];out=dict(parent=V,source_worker=meta['worker'],source_event=2,destination_event=0,frames=meta['frames'],solver_sha=sha(Path(__file__)),pose=poses[best['pose']],tests=tests,screen=screening);(D/'result.json').write_text(json.dumps(out));print(best,flush=True)
if __name__=='__main__':main()

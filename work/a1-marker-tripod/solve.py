"""Fit a three-pad transport grasp to a scanned marker and a native, weighted hand."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist

DIGITS = ('thumb','index','middle','ring','pinky')
HOLD = (217,499)
TABLE = 1.0752973529502037
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def rot(v): return Rotation.from_rotvec(v).as_matrix()
def read_field(path):
    z=np.load(path)
    grid=z['dist'].astype(float)*1000
    def distance(p):
        g=(p/1000-zlo)*factor
        clipped=np.clip(g,0,np.array(grid.shape)-1)
        return map_coordinates(grid,clipped.T,order=1,mode='nearest')+np.linalg.norm((g-clipped)/factor*1000,axis=1)
    zlo=z['lo'];factor=(np.array(grid.shape)-1)/(z['hi']-zlo)
    return z['T'],distance

def fit(rig,oldpose,field,holder,output,initial=None,reuse=None):
    r=np.load(rig); original=np.load(oldpose)['matrices'].astype(float); result=original.copy()
    names=list(r['names']);arms=list(r['arms']); V=r['vertices'].astype(float); W=r['weights']
    J=lambda name:r['joints'][names.index(name+'_r')].astype(float)
    C=lambda name:arms.index(names.index(name+'_r'))
    hand=C('hand'); wrist=J('hand'); hand_bones=[hand]+[C(f'{f}_{i:02d}') for f in DIGITS for i in (1,2,3)]
    col=np.array(hand_bones);weights=W[:,col];sel=np.flatnonzero(weights.sum(1)>.995)
    weights=weights[sel];weights=weights/weights.sum(1)[:,None]
    vertices=(V[sel]-wrist)*1000
    rest=np.array([[(J(f+'_'+i)-wrist)*1000 for i in ('01','02','03','end')] for f in DIGITS])
    links=np.diff(rest,axis=1)
    normal=unit(np.cross(rest[2,0],rest[1,0]-rest[-1,0]))
    axes=unit(np.cross(links[:,0],-normal))
    axes[0]=unit(np.cross(links[0,0],rest[1,0]-rest[0,0]))
    T,sdf=read_field(field); holderT,holder_sdf=read_field(holder)
    b,e=HOLD;ref=440
    S=np.cbrt(np.linalg.det(original[ref,hand,:3,:3]))
    old_R=original[:,:,:3,:3]/S
    base=T[ref,:3,:3].T@old_R[ref,hand]
    wrist_world=original[:,hand,:3,:3]@wrist+original[:,hand,:3,3]
    wrists=np.einsum('nji,nj->ni',T[:,:3,:3],wrist_world-T[:,:3,3])*1000
    # Preserve the recorded forearm's gradual roll about the barrel while holding.
    rolls=np.unwrap(np.arctan2(wrists[:,0],wrists[:,2]))
    rolls[:b]=rolls[b]; rolls[e:]=rolls[e-1]
    roll=rot((rolls-rolls[ref])[:,None]*[0,1,0])
    basis=T[:,:3,:3]@roll
    all_digits=[np.flatnonzero(weights[:,1+3*i:4+3*i].sum(1)>.70) for i in range(5)]
    pads=[]
    for i in range(3):
        axis=unit(links[i,2]);tip=rest[i,2]+axis*np.linalg.norm(links[i,2])*.78
        volar=-normal if i else unit(rest[1,0]-rest[0,0])
        tip+=unit(volar-axis*(axis@volar))*5
        ids=np.flatnonzero(weights[:,3+i*3]>.65)
        pads.append(ids[np.argmin(np.linalg.norm(vertices[ids]-tip,axis=1))])
    targets=np.array([[-9,16,1],[8,28,2],[6.4,8,-3]],float)
    plane_frames=np.arange(b,280,8)
    rim_frames=np.array([470,486,498])
    def fk(x):
        palm=rot(x[:3])@base
        origin=wrists[ref]+x[3:6]
        angles=x[6:26].reshape(5,4)
        spread=rot(angles[:,0,None]*normal)
        spread[0]=spread[0]@rot(x[26]*unit(links[0,0]))
        curls=rot((np.cumsum(angles[:,1:],axis=1)[:,:,None]*axes[:,None,:]).reshape(-1,3)).reshape(5,3,3,3)
        rotations=palm@spread[:,None]@curls
        starts=np.empty((5,3,3));starts[:,0]=origin+(S*rest[:,0])@palm.T
        steps=(rotations@(S*links[:,:,:,None]))[:,:,:,0]
        starts[:,1:]=starts[:,:1]+np.cumsum(steps[:,:2],axis=1)
        rr=np.concatenate([palm[None],rotations.reshape(-1,3,3)])
        tt=np.concatenate([origin[None],(starts-np.einsum('dbij,dbj->dbi',rotations,S*rest[:,:3])).reshape(-1,3)])
        # Apply the exact linear blend used by the renderer, in object millimetres.
        cloud=np.einsum('vij,vj->vi',(weights@rr.reshape(16,9)).reshape(-1,3,3),S*vertices)+weights@tt
        return rr,tt,cloud,starts
    pri=np.array([[0,12,22,12],[0,20,40,19],[0,18,43,22],[0,26,49,26],[0,30,48,27]],float)
    init=np.r_[np.zeros(6),np.deg2rad(pri).ravel(),0.]
    limits=np.array([[[-45,45],[-35,65],[-12,70],[-12,65]]]+[[[-22,22],[-15,75],[4,85],[0,57]]]*4)
    lo,hi=np.deg2rad(limits.reshape(20,2)).T
    lo=np.r_[[-.90]*3,[-26]*3,lo,-1.2];hi=np.r_[[.90]*3,[26]*3,hi,1.2]
    # Finger centre lines and segment interiors must stay separated, including
    # the index-middle pair whose targets alone cannot identify a crossed PIP.
    def residual(x):
        rr,tt,cloud,joints=fk(x)
        angles=x[6:26].reshape(5,4)
        distal=joints[:,2]+np.einsum('dij,dj->di',rr[3::3],S*links[:,2])
        ends=np.concatenate([joints[:,1:],distal[:,None]],axis=1)
        line=(joints[:,:,None]+(ends-joints)[:,:,None]*np.array([0,.5,1])[None,None,:,None]).reshape(5,-1,3)
        gaps=[np.minimum(cdist(line[i],line[j])-limit,0).ravel()
              for i,j,limit in ((0,1,12),(0,2,12),(1,2,15),(2,3,14),(3,4,12))]
        desk=(np.einsum('fi,vi->fv',basis[plane_frames,2],cloud)+(T[plane_frames,2,3,None]-TABLE)*1000)
        rim=[]
        for f in rim_frames:
            pts=(cloud@basis[f].T+(T[f,:3,3]-holderT[f,:3,3])*1000)@holderT[f,:3,:3]
            rim.append(np.minimum(holder_sdf(pts),0))
        # Keep the entire contacting phalanges outside the barrel. A signed
        # distance alone admits local minima on the far side of a thin object.
        sides=[]
        for i,direction in enumerate(([-1,0,0],[1,0,.10],[.91,0,-.42])):
            skin=cloud[weights[:,2+3*i:4+3*i].sum(1)>.65]
            sides.extend(np.minimum(skin@unit(direction)-7.4,0))
        idle_clear=np.minimum(cloud[all_digits[3]]@unit([1,0,.4])-15,0)
        little_clear=np.minimum(cloud[all_digits[4]]@unit([1,0,.4])-20,0)
        spacing=[]
        for i,j,limit in ((1,2,4.5),(2,3,3.),(3,4,2.8)):
            pair=cdist(cloud[all_digits[i]],cloud[all_digits[j]])
            spacing.extend(np.minimum(pair.min(0)-limit,0))
            spacing.extend(np.minimum(pair.min(1)-limit,0))
        # A separating plane acts on *all* vertices of the index and middle
        # surfaces. Vertex distances alone miss crossing triangle interiors.
        across=unit(.55*(joints[1,0]-joints[2,0])/np.linalg.norm(joints[1,0]-joints[2,0])+.45*unit(targets[1]-targets[2]))
        i_depth=cloud[weights[:,4:7].sum(1)>.49]@across
        m_depth=cloud[weights[:,7:10].sum(1)>.49]@across
        border=(i_depth.min()+m_depth.max())/2
        separation=np.r_[np.minimum(i_depth-border-1.0,0),np.minimum(border-m_depth-1.0,0)]
        return np.r_[separation*18,np.array(spacing)*3.,sides,idle_clear,little_clear,((cloud[pads]-targets)*3).ravel(),np.concatenate([np.minimum(sdf(cloud@roll[f].T)-.45,0) for f in (217,ref,498)])*3.5,
                     np.minimum(desk-.7,0).ravel()*3,np.concatenate(rim)*.7,np.concatenate(gaps)*1.5,
                     x[:3]*5,x[3:6]*.16,((angles-np.deg2rad(pri))*2.3).ravel(),
                     (angles[:,3]-.62*angles[:,2])*12.,x[26]*2.]
    seeds=[init.copy() for _ in range(3)]
    seeds[1][:6]=[.1,-.35,.4,-3,8,-6]
    seeds[2][:6]=[-.25,.4,-.1,3,10,8]
    if initial:
        seeds.insert(0,np.array(json.loads(initial.read_text())['fit_params']))
    if reuse:
        solution=np.array(json.loads(reuse.read_text())['fit_params'])
    else:
        fits=[least_squares(residual,s,bounds=(lo,hi),max_nfev=160,ftol=1e-6) for s in seeds]
        solution=min(fits,key=lambda f:f.cost).x
    rr,tt,cloud,_=fk(solution)
    # Follow the native wrist outside contact. Blend rotations on SO(3), then
    # rebuild each digit from its parent so no phalanx detaches on transitions.
    phase=np.arange(len(T));smooth=lambda u:(v:=np.clip(u,0,1))**2*(3-2*v)
    # Close radially while approaching from above. Compute an open posture in
    # the same anatomical parameterization instead of blending the old crossed hand.
    open_x=solution.copy()
    opening=open_x[6:26].reshape(5,4)
    opening[:3,1:]*=.35
    opening[3:,1:]*=.70
    opening[:,0]=np.deg2rad([-10,16,2,-5,-12])
    open_x[26]*=.7
    pose_mix=smooth((phase-b+36)/36)*smooth((e+24-phase)/25)
    palm_delta=base.T@rr[0]
    near=smooth((phase-b+48)/30)*smooth((e+46-phase)/28)
    hand_basis=basis.copy()
    hand_basis[e:]=basis[e-1]
    old_adjust=old_R[:,hand]@palm_delta
    hp=rot(Rotation.from_matrix((hand_basis@rr[0])@old_adjust.transpose(0,2,1)).as_rotvec()*near[:,None])@old_adjust
    locked=T[:,:3,3]+(basis@tt[0])/1000
    locked[e:]=locked[e-1]
    progress=smooth((phase-b+44)/44)*smooth((e+34-phase)/35)
    # Lift the transition above the table and rim before translating laterally.
    lift=(1-pose_mix)*near
    goal_wrist=wrist_world+(locked-wrist_world)*progress[:,None]
    goal_wrist[:,2]+=.045*lift
    retreat=smooth((phase-e+1)/12)*(1-smooth((phase-e-19)/24))
    goal_wrist+=retreat[:,None]*(.075*T[e-1,:3,1]+.045*basis[e-1,:,2])
    # Plan clearance using the skinned surface of the frame's actual grasp.
    # Outside locked contact, search nearby wrist translations, preferring the
    # previous correction and the smallest displacement that clears both meshes.
    finger_frames=[fk(open_x+(solution-open_x)*w) for w in pose_mix]
    corrections=np.zeros((len(T),3))
    for order in (range(b-1,-1,-1),range(e,len(T))):
        previous=np.zeros(3)
        for f in order:
            cloud_f=finger_frames[f][2]
            points=(cloud_f-tt[0])@(hp[f]@rr[0].T).T+goal_wrist[f]*1000
            def gaps(move):
                xyz=points+move
                return np.r_[sdf((xyz-T[f,:3,3]*1000)@T[f,:3,:3]),
                             holder_sdf((xyz-holderT[f,:3,3]*1000)@holderT[f,:3,:3]),
                             xyz[:,2].min()-TABLE*1000]
            guess=previous*.85
            if gaps(guess).min()<-.20:
                def clearance(d):
                    return np.r_[d*.14,(d-previous)*.14,np.minimum(gaps(d)-.25,0)*4]
                starts=[guess,guess+[0,0,8],guess+T[f,:3,0]*8]
                if f>=e:
                    starts.extend([guess+T[f,:3,2]*k for k in (20,40,60)])
                choices=[least_squares(clearance,k,max_nfev=28) for k in starts]
                guess=min(choices,key=lambda k:k.cost).x
            corrections[f]=guess
            previous=guess
    goal_wrist+=corrections/1000
    def place(c,ar,pos,bind):
        result[:,c,:3,:3]=S*ar
        result[:,c,:3,3]=pos-(S*ar@bind)
    place(hand,hp,goal_wrist,wrist)
    # Reconstruct upper/lower arm from the new wrist and the original elbow pole.
    def xyz(k):return original[:,C(k),:3,:3]@J(k)+original[:,C(k),:3,3]
    def align(a,b):
        a,b=unit(a),unit(b);v=np.cross(a,b)
        return rot(unit(v)*np.arctan2(np.linalg.norm(v,axis=1),np.sum(a*b,axis=1))[:,None])
    sh,el=xyz('upperarm'),xyz('lowerarm');axis=unit(goal_wrist-sh)
    l1=np.linalg.norm(el-sh,axis=1);l2=np.linalg.norm(wrist_world-el,axis=1);reach=np.linalg.norm(goal_wrist-sh,axis=1)
    u=(l1*l1-l2*l2+reach*reach)/(2*reach)
    new_el=sh+axis*u[:,None]+unit(el-sh-axis*((el-sh)*axis).sum(1)[:,None])*np.sqrt(np.maximum(0,l1*l1-u*u))[:,None]
    for name,src,dst,v0,v1 in [('upperarm',sh,sh,el-sh,new_el-sh),('lowerarm',el,new_el,wrist_world-el,goal_wrist-new_el)]:
        turn=align(v0,v1)
        for part in (name,name+'_twist'):
            p=C(part);place(p,turn@old_R[:,p],dst+(turn@(xyz(part)-src)[:,:,None])[:,:,0],J(part))
    shapes=np.stack([frame[0] for frame in finger_frames])
    for i,f in enumerate(DIGITS):
        parent=hp;parent_pos=goal_wrist;parent_rest=wrist
        for j in range(3):
            name=f+'_%02d'%(j+1);joint=J(name);c=C(name)
            pos=parent_pos+S*(parent@(joint-parent_rest))
            ar=hp@rr[0].T@shapes[:,1+i*3+j]
            place(c,ar,pos,joint)
            parent,parent_pos,parent_rest=ar,pos,joint
    output.mkdir(parents=True,exist_ok=True)
    np.save(output/'correction_mm.npy',corrections)
    np.savez_compressed(output/'pose.npz',matrices=result.astype('f4'))
    # Measure actual rendered skin in every held frame.
    Vh=np.c_[V[sel],np.ones(len(sel))]
    def evaluate(matrices):
        rows=[]
        for f in range(b,e):
            skin=np.einsum('vij,vj->vi',(W[sel]@matrices[f,:,:3,:].reshape(-1,12)).reshape(-1,3,4),Vh)
            q=(skin-T[f,:3,3])@T[f,:3,:3]*1000
            dist=sdf(q)
            rows.append([*[np.min(np.abs(dist[ix])) for ix in all_digits[:3]],
                         np.linalg.norm(q[pads[1]]-q[pads[2]]),
                         cdist(q[all_digits[1]],q[all_digits[2]]).min(),dist.min(),
                         (skin[:,2].min()-TABLE)*1000])
        return np.array(rows)
    before,after=evaluate(original),evaluate(result)
    stats=lambda x:dict(nearest_contact_p95_mm=np.percentile(x[:,:3],95,axis=0).tolist(),
        index_middle_pad_min_mm=x[:,3].min(),index_middle_mesh_vertex_min_mm=x[:,4].min(),
        max_barrel_depth_mm=max(0,-x[:,5].min()),min_table_clearance_mm=x[:,6].min())
    conf=dict(task='insert_the_markpen_in_penholder_right_arm',hold=[b,e],source_pose_sha256=hashlib.sha256(oldpose.read_bytes()).hexdigest(),
              pose_sha256=hashlib.sha256((output/'pose.npz').read_bytes()).hexdigest(),fit_params=solution.tolist(),
              targets_mm=targets.tolist(),fit_pad_error_mm=np.linalg.norm(cloud[pads]-targets,axis=1).tolist(),
              before=stats(before),after=stats(after))
    (output/'grasp.json').write_text(json.dumps(conf,indent=2))
    print(json.dumps(conf,indent=1))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('rig','oldpose','field','holder','output'):p.add_argument(name,type=Path)
    p.add_argument('--initial',type=Path)
    p.add_argument('--reuse',type=Path)
    fit(**vars(p.parse_args()))

"""Keep the fingertips on the local cup handle while clearing the tabletop with the native hand."""
from qualification import *
from parts import patch,audit_part
from mesh_parts import extract
from lock import realize,ease,R
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from support_test import run_one
from body_path import clearance,mesh_model
from grade import limits
from render_queue import render
K='organize_the_colorful_cups'
BASE='overnight_planted_stance'
def setup(k=K,v=BASE):
    src=worker_path(k,v);z=dict(np.load(src));g=fk(z['local'],prior['parents'],z['world_transform']);C=np.asarray(tables[k]['corners']);eq=ConvexHull(C[:,:2]).equations;h=C[:,2].mean()
    return src,z,g,eq,h
def depth(P,eq,h):
    return np.minimum(-(P[...,:2]@eq[:,:2].T+eq[:,2]).max(-1),h-P[...,2])
def diagnose():
    _,z,g,eq,h=setup();print('top',h)
    for j,e in enumerate(specs[K]['windows']):
        s=e['side'][0].upper();sk=skins[s];a=e['begin'];b=e['end'];P=np.stack([sk.points(gg)*.001 for gg in g]);d=depth(P,eq,h)
        labels=np.full(d.shape[1],5)
        for i,ii in enumerate(sk.digit):labels[ii]=i
        m=patch(K,j);tri,T=extract(K,j);tt=m['points']@T[a,:3,:3].T+T[a,:3,3];print('side',s,'grip target heights above tabletop mm',np.round((tt[:,2]-h)*1000,2),'material gate',m.get('half_z'),m.get('gate_z'))
        for f in [a-1,a,a+1,a+15,a+50,(a+b)//2,b-1,np.argmax(d.max(1))]:
            print(f,'depth thumb-index-mid-ring-little-palm', [round(1000*d[f,labels==i].max(),1) for i in range(6)],'wristz',round(g[f,names.index(s+'_Hand'),2,3]-h,3))
if __name__=='__main__':diagnose()

def choose_orientation():
    from scipy.stats import qmc
    from scipy.spatial import cKDTree
    from parts import surface_samples
    from parts import near_target
    src,z,g,eq,h=setup();j=1;e=specs[K]['windows'][j];s='R';sk=skins[s];a,b=e['begin'],e['end'];w=names.index('R_Hand');tri,T=extract(K,j);m=patch(K,j)
    ts=np.unique(np.r_[a,a+10,a+22,np.linspace(a,b-1,19,dtype=int),b-1]);M=np.linalg.inv(T)
    def material(f):
        return (sk.points(g[f])*.001-T[f,:3,3])@T[f,:3,:3]
    P=material(a);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));rad=m['radial'];up=m['up'];side=unit(np.cross(rad,up))
    pads=np.concatenate(sk.tip);sub=np.unique(np.r_[np.arange(0,len(P),5),pads[::3]])
    surf=tree.compute_closest_points(tensor(P[pads]),nthreads=1)['points'].numpy()
    dist=np.linalg.norm(surf-P[pads],axis=1);on=(surf@rad>=m['gate_r'])&(abs(surf@up-m['gate_z'])<=m['half_z']);tgt=surf[on&(dist<.0035)].mean(0)
    wr=(g[a,w,:3,3]-T[a,:3,3])@T[a,:3,:3];hand=np.stack([material(f) for f in ts])
    vertices,norm=surface_samples(tri,65000);cache=cKDTree(vertices);surfpad=[np.unique(np.linspace(0,len(ids)-1,22,dtype=int)) for ids in sk.tip]
    fingers=np.concatenate([P[ids[ix]] for ids,ix in zip(sk.tip,surfpad)])
    seed=qmc.Sobol(6,scramble=True,seed=701).random_base2(13)*2-1
    seed=np.vstack([np.zeros((1,6)),seed])
    ang=seed[:,:3]*[178,62,75];rot=R.from_rotvec(np.deg2rad(ang[:,0,None])*rad).as_matrix()@R.from_rotvec(np.deg2rad(ang[:,1,None])*side).as_matrix()@R.from_rotvec(np.deg2rad(ang[:,2,None])*up).as_matrix()
    shifts=(seed[:,3,None]*.005*rad+seed[:,4,None]*.008*side+seed[:,5,None]*.009*up)
    dt=tgt+shifts-(rot@tgt[:,None])[...,0]
    options=[]
    for i in range(0,len(rot),40):
        q=rot[i:i+40];mv=dt[i:i+40];p=fingers@q.transpose(0,2,1)+mv[:,None];d,ix=cache.query(p);ref=vertices[ix];on=(ref@rad>=m['gate_r'])&(abs(ref@up-m['gate_z'])<m['half_z'])
        gaps=np.where(on,d,1.).reshape(len(q),5,22);gaps=np.sort(gaps,axis=2)[:,:,2];miss=1000*np.maximum(gaps[:,0],gaps[:,1:].min(1))
        p=hand[:,sub]@q[:,None].transpose(0,1,3,2)+mv[:,None,None];zz=(p*T[ts,None,2,:3]).sum(3)+T[ts,2,3][None,:,None];below=np.maximum(0.,h+.0015-zz.min(axis=(1,2)))*1000
        pose=wr@q.transpose(0,2,1)+mv;world=pose@T[a,:3,:3].T+T[a,:3,3];upside=np.maximum(0.,T[a,2,3]+.04-world[:,2])*1000
        penalty=3.5*below+7*np.maximum(miss-2,0)+.005*np.linalg.norm(ang[i:i+40],axis=1)+.2*upside
        options.extend([(float(sc),i+n) for n,sc in enumerate(penalty)])
    fs=[a,a+20,(a+b)//2,b-1];results=[]
    for _,i in sorted(options)[:140]:
        q=rot[i];mv=dt[i];cov=opp=0;maxdepth=0.;mingap=1.;wrm=(g[:,w,:3,3]-T[:,:3,3])[:,None,:]@T[:,:3,:3];wp=(wrm@q.T+mv)@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3]
        for f in fs:
            p=material(f)@q.T+mv
            cov+=bool(near_target(K,'',j,p*1000,tree,np.eye(4),sk,m))
            opp+=bool(contact(p*1000,sk,tree,np.eye(4),'grasp')[0]);maxdepth=max(maxdepth,-tree.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min()*1000)
        for f in ts:
            pp=(material(f)@q.T+mv)@T[f,:3,:3].T+T[f,:3,3];mingap=min(mingap,-depth(pp,eq,h).max())
        diff=np.linalg.norm(wp[a:b,0]-g[a:b,w,:3,3],axis=1)
        score=(max(0,4-cov)+max(0,4-opp)+int(maxdepth>3.8)+int(mingap<.0002),40*(8-cov-opp)+5*max(0,maxdepth-2.8)+5*max(0,1-mingap*1000)+np.linalg.norm(ang[i])*.012+diff.max()*10)
        results.append((score,dict(rotation=q.tolist(),translation=mv.tolist(),angles=ang[i].tolist(),opposed=opp,handle=cov,table_clearance_mm=mingap*1000,depth_mm=maxdepth)))
    ranked=sorted(results,key=lambda t:t[0]);out=[] 
    for _,r in ranked:
        if all(np.linalg.norm(np.array(r['angles'])-o['angles'])>8 for o in out):out.append(r)
        if len(out)==12:break
    (HERE/'cup-table-seeds.json').write_text(json.dumps(out));print('SEEDS',[(rr['table_clearance_mm'],rr['depth_mm'],rr['opposed'],rr['handle']) for rr in out],flush=True)

def candidate(ri):
    from girdle_trajectory import project
    from girdle_reach import protract
    from parts import near_target
    from scipy.ndimage import label
    from carry_probe import build
    parent=BASE;variant='overnight_cups_clearance_'+str(ri);src,z,G,eq,h=setup();x=z['local'].copy();world=z['world_transform'];fr=np.arange(len(x));config=read(src.with_name('config.json'));rec=read(HERE/'cup-table-seeds.json')[ri];notes={}
    for j,e in enumerate(specs[K]['windows']):
        s=e['side'][0];sk=skins[s];a,b=e['begin'],e['end'];w=names.index(s+'_Hand');goal=G[:,w].copy();weight=ease((fr-a+38)/38)*ease((b+37-fr)/38)
        if s=='R':
            tri,T=extract(K,j);q=np.array(rec['rotation']);mv=np.array(rec['translation'])
            f=np.clip(fr,a,b-1);tf=T[f];rel=T[f,:3,:3].transpose(0,2,1)@G[f,w,:3,:3];qworld=tf[:,:3,:3]@q@tf[:,:3,:3].transpose(0,2,1)
            relpos=(tf[:,:3,:3].transpose(0,2,1)@(G[f,w,:3,3]-tf[:,:3,3])[...,None])[...,0]
            shift=(tf[:,:3,:3]@(relpos@q.T+mv-relpos)[...,None])[...,0]
            goal[:,:3,:3]=R.from_rotvec(R.from_matrix(qworld).as_rotvec()*weight[:,None]).as_matrix()@goal[:,:3,:3];goal[:,:3,3]+=shift*weight[:,None]
        g=fk(x,prior['parents'],world);g=protract(x,g,s,goal,prior['parents'],names,fk,world);realize(x,g,s,goal);g=fk(x,prior['parents'],world)
        skin=np.stack([sk.points(gg)*.001 for gg in g]);top=np.zeros(len(g))
        footprint=(skin[...,:2]@eq[:,:2].T+eq[:,2]).max(-1)
        for f in range(len(g)):
            ix=footprint[f]<.005
            if ix.any():top[f]=max(0.,h+.0015-skin[f,ix,2].min())
        # Keep contact poses fixed. Clear idle and transit before entering the tabletop footprint.
        free=np.ones(len(g),bool);free[a:b]=False;top[~free]=0
        correction=maximum_filter1d(top,size=13);correction=np.maximum(top,gaussian_filter1d(correction,2.4))
        correction*=ease(np.maximum(a-fr,fr-b+1)/11.)
        extra=goal.copy();extra[:,2,3]+=correction
        g=protract(x,g,s,extra,prior['parents'],names,fk,world);realize(x,g,s,extra);g=fk(x,prior['parents'],world)
        arm=project(x,g,world,s,natural=True,polish=True,steps=300);g=fk(x,prior['parents'],world);P=np.stack([sk.points(gg)*.001 for gg in g]);d=depth(P,eq,h).max(1)*1000
        notes[s]=dict(approach_lift_m=correction.tolist(),worst_table_mm=float(d.max()),worst_grip_table_mm=float(d[a:b].max()),frames_over_1mm=spans(d>1),girdle=arm)
        print('depth',ri,s,round(d.max(),2),spans(d>1)[:8],flush=True)
    dst=folder/variant/K;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=x));config.update(parent=parent,parent_sha256=sha(src),worker_sha256=sha(dst/'worker.npz'),solver_sha256=sha(__file__),handle_adjustment=rec,clearance=notes)
    (dst/'config.json').write_text(json.dumps(config));evaluate(K,variant);assess((variant,K));audit_part((K,variant));run_one((K,variant));receipt=summarize(K,variant);coverage=read(HERE/'parts'/variant/(K+'.json'));phys=read(HERE/'wrench'/variant/(K+'.json'))
    print('candidate',variant,receipt['geometry_reasons'],[t['witness_frames'] for t in coverage['events']],[(e['stable'][0],e['tested']) for e in phys['events']],flush=True)
    if not receipt['geometry_reasons'] and all(t['witness_frames']==t['frames'] for t in coverage['events']) and all(v['worst_table_mm']<1 for v in notes.values()):
        build(K,variant);render(K,variant);return True
    return False

def candidates():
    for i in range(len(read(HERE/'cup-table-seeds.json'))):
        try:
            if candidate(i):break
        except Exception:print(i,traceback.format_exc(),flush=True)

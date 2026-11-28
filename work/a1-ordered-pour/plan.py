"""Transport fitted contact bands with a continuous elbow plane and minimum-jerk transitions."""
import sys,os
jobs=sys.argv[1:]
from model import *
from parcel_contact_smooth import average_rotation
from scipy.ndimage import gaussian_filter1d
V=os.getenv('POUR_VARIANT','ordered_pour')
def pose(c,C,i):
    s=c['s'];z=c['z'];x=z['local'].copy();N=len(x);b,e=c['b'],c['e'];fr=np.arange(N);skeleton=z['world_transform'];G=c['g'];W=G[:,c['wr']];active=ease((fr-b+46)/40)*ease((e+34-fr)/32)
    priorw=W.copy();priorw[:,:3,:3]=average_rotation(W[:,:3,:3],2.7);priorw[:,:3,3]=gaussian_filter1d(W[:,:3,3],2.7,axis=0,mode='nearest')
    rg=np.eye(4);rg[:3,:3]=C['wrist'][i];rg[:3,3]=C['pos'][i]*.001;wanted=c['O']@rg;delta=np.linalg.solve(priorw,wanted);delta[:b]=delta[b];delta[e:]=delta[e-1]
    des=priorw@delta;des[:,:3,:3]=mix(priorw[:,:3,:3],des[:,:3,:3],active);des[:,:3,3]=priorw[:,:3,3]+(des[:,:3,3]-priorw[:,:3,3])*active[:,None]
    for bn in ['Clavicle','Upperarm','Forearm','Hand']:
        j=names.index(s+'_'+bn);x[:,j,:3,:3]=average_rotation(x[:,j,:3,:3],3.)
    G=fk(x,prior['parents'],skeleton)
    # Add only required reach, using a smoothed upper torso rotation when the original arm was already extended.
    sh,el,hand=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand')];S,E,H=G[:,sh,:3,3],G[:,el,:3,3],G[:,hand,:3,3];root=names.index('Spine01');lever=S-G[:,root,:3,3];aim=unit(des[:,:3,3]-S);axis=unit(np.cross(lever,aim));gap=np.linalg.norm(des[:,:3,3]-S,axis=1)-np.linalg.norm(E-S,axis=1)-np.linalg.norm(H-E,axis=1)
    u=gaussian_filter1d(axis*(active*np.clip((gap+.007)/np.maximum(.1,(np.cross(axis,lever)*aim).sum(1)),0,.20))[:,None],3,axis=0,mode='nearest')
    x[:,root,:3,:3]=G[:,prior['parents'][root],:3,:3].transpose(0,2,1)@R.from_rotvec(u).as_matrix()@G[:,root,:3,:3]
    G=fk(x,prior['parents'],skeleton);realize(x,G,s,des);j=c['js'].ravel();ref=C['digits'][i].reshape(15,3,3)
    fingers(x,j,ref,active)
    return x
def sample(c,p,f):
    T=c['T'][f];q=(p*.001-T[:3,3])@T[:3,:3];r=c['tree'].compute_closest_points(tensor(q),nthreads=1);cp=r['points'].numpy();ds=np.linalg.norm(q-cp,axis=1)*1000;pa=material(c,f,p);centres=np.stack([pa[a].mean(0) for a in c['pads'][1:]]);spacing=c['sign']*(centres[:-1,2]-centres[1:,2]);F=c['F'];i=np.abs(F['z']*1000-centres[:,2,None]).argmin(1)
    gr=[c['palm'],*c['pads']];contact=[];pts=[]
    if c['water']:
        _,_,rad=handle_surface(pa,F);cen=F['center'][:2];inward=unit(np.median(c['xyz'][::20,:2],axis=0)-cen);side=rad@inward
    for a,j in enumerate(gr):
        mask=(ds[j]<2.5)&(pa[j,2]>F['z0']*1000-1)&(pa[j,2]<F['z1']*1000+1)
        if c['water'] and a==0:mask &= side[j]<-.15
        if c['water'] and a>=2:mask &= side[j]>.15
        n=j[mask];contact.append(float(c['area'][n].sum()) if len(n)>=3 else 0);pts.append(pa[n].mean(0) if len(n) else np.zeros(3))
    return np.r_[spacing,centres[:,2].mean()-c['mid'],contact]
def movement(c,x):
    g=fk(x,prior['parents'],c['z']['world_transform']);w=g[:,c['wr']];rel=np.linalg.solve(c['O'],w);b,e=c['b'],c['e'];q=rel[b:e,:3,3]*1000;rot=rel[b:e,:3,:3];dr=R.from_matrix(rot[:-1].transpose(0,2,1)@rot[1:]).as_rotvec();el=g[:,names.index(c['s']+'_Forearm'),:3,3]*1000
    return dict(wrist_object_accel_peak_mm_f2=float(np.linalg.norm(np.diff(q,n=2,axis=0),axis=1).max()),wrist_object_step_peak_deg=float(np.rad2deg(np.linalg.norm(dr,axis=1).max())),elbow_accel_p99_mm_f2=float(np.quantile(np.linalg.norm(np.diff(el,n=2,axis=0),axis=1),.99)))
def choose(k):
    c=context_for(k);C=dict(np.load(HERE/k/os.getenv('POUR_BANK','bank.npz')));b,e=c['b'],c['e'];N=len(c['g']);sk=c['sk'];s=c['s'];sel=np.unique(np.r_[np.linspace(b,e-1,16).astype(int),np.arange(b-40,b,4),np.arange(e,min(N,e+34),4)]);ranks=[]
    for i in range(len(C['loss'])):
        x=pose(c,C,i);g=fk(x[sel],prior['parents'],c['z']['world_transform']);m=[];cross=[];opp=[]
        for f,M in zip(sel,g):
            p=sk.points(M);cross.append(bool(crossings(p,sk,M,s)))
            if b<=f<e:
                m.append(sample(c,p,f));opp.append(contact(p,sk,c['tree'],np.linalg.inv(c['T'][f]),'opposition')[0])
        a=np.array(m);inside=(sel>=b)&(sel<e);finger=(a[:,6:]>0).sum(1);ok=(a[:,5]>0)&(finger>=3)
        if c['water'] or 'redwine' in k:ok &= a[:,4]>0
        maxangle=0
        for j in [names.index(s+'_'+n) for n in ['Upperarm','Forearm','Hand','Clavicle']]+c['js'].ravel().tolist():
            acc=R.from_matrix(prior['rest'][j,:3,:3].T@x[:,j,:3,:3]).magnitude();maxangle=max(maxangle,np.rad2deg(acc).max()-limits(names[j])[0])
        score=850*np.mean(~ok)+650*np.mean(np.array(opp)==0)+3500*np.sum(np.array(cross)[inside])+1.5*np.sum(np.array(cross)[~inside])+60*max(0,maxangle-1)**2+32*max(0,8-a[:,:3].min())**2+150*max(0,3-finger.min())+.025*C['loss'][i]
        ranks.append((round(float(score),2),i,int(ok.sum()),int((np.array(opp)==0).sum()),int(np.sum(cross)),round(maxangle,2),round(float(a[:,:3].min()),1)))
    ranks.sort();best=int(os.environ.get('ORDER_RANK','0'));i=ranks[best][1];x=pose(c,C,i);d=folder/V/k;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'worker.npz',**dict(c['z'],local=x))
    cfg=dict(key=k,side=s,start=b,end_exclusive=e,parent_sha256=sha(c['source']),source=str(c['source']),worker_sha256=sha(d/'worker.npz'),feature_bounds_m=[c['F']['z0'],c['F']['z1']],object=c['ev']['object'],joint_names=[names[j] for j in c['js'].ravel()],digit_rotations=C['digits'][i].tolist(),wrist_reference_mm=C['pos'][i].tolist(),wrist_reference_rotation=C['wrist'][i].tolist(),pad_targets_mm=C['targets'][i].tolist(),parameters=C['parameters'][i].tolist(),candidate=i,ranks=ranks,smoothness_before=movement(c,c['z']['local']),smoothness_after=movement(c,x))
    (d/'config.json').write_text(json.dumps(cfg,default=lambda a:a.tolist()));print(k,ranks[:4],cfg['smoothness_after'],flush=True)
if __name__=='__main__':
    for k in jobs:choose(k)

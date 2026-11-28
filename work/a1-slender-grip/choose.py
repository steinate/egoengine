"""Select continuous stretches of bounded candidate IK, using measured contact per frame."""
from audit import *
from contact_gaps import valid_measure
from transport import sha
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import sys

def merge(root,k):
 c=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
 methods=[n for n in ['surface','smooth','opposed','settled','pads','fits'] if (c/n/k/'worker.npz').is_file()]
 if not methods:return
 z=[dict(np.load(c/n/k/'worker.npz')) for n in methods]
 base={j:v.copy() for j,v in z[0].items()};g=[fk(d['local'],h['parents'],d['world_transform']) for d in z]
 cfg=json.loads((c/methods[0]/k/'config.json').read_text())
 for ev in cfg['events']:
    row=ev['source'];si=row['side'];field=c/'a1-hoi-quality'/k/'objects'/row['object']/'field.npz';T,sd=field_data(field)
    sk=Skin(c/f'a1-slender-grip/skin-{si}.npz',h,si);b,e=row['start'],row['stop'];fi=np.arange(b,e)
    js=[sk.names.index(si+'_'+n) for n in ['Clavicle','Upperarm','Forearm','Hand']+[d+str(i) for d in DIGITS for i in (1,2,3)]]
    mat=np.stack([d['local'][fi[:,None],js,:3,:3] for d in z],1)
    cost=np.empty((len(fi),len(z)));vld=cost.copy()
    gaps=[];width=min(75,max(42,1.25*row['pca_extent_mm'][1]))
    for j,gg in enumerate(g):
      for i,f in enumerate(fi):
        v=sk.points(gg[f]);dist=sd((v-T[f,:3,3]*1000)@T[f,:3,:3]);gap=[abs(dist[ix]).min() for ix in sk.tip[:3]]
        ok=valid_measure(v,sk,T[f],sd,width);vld[i,j]=ok
        cross=hits(v[sk.faces[1]],v[sk.faces[2]])>0
        cost[i,j]=30*(not ok)+35*max(0,-dist.min()-1.1)**2+9*max(0,gap[0]-1)**2+7*max(0,min(gap[1:])-1)**2+200*cross+.5*(gap[0]+min(gap[1:]))
    w=np.array([3,5,5,8]+[1]*15)[None,:,None,None]
    diff=((mat[:,:,None]-mat[:,None,:])**2*w).sum((3,4,5))
    stay=np.eye(len(z));dp=cost[0];backs=[]
    for i in range(1,len(fi)):
        cc=dp[:,None]+diff[i]*6+14*(1-stay);bp=cc.argmin(0);dp=cc[bp,np.arange(len(z))]+cost[i];backs.append(bp)
    states=[dp.argmin()]
    for bp in reversed(backs):states.append(bp[states[-1]])
    states=np.array(states[::-1]);alpha=gaussian_filter1d(np.eye(len(z))[states],2.2,axis=0,mode='nearest')
    span=np.arange(max(0,b-18),min(len(base['local']),e+18));weights=alpha[(span-b).clip(0,len(fi)-1)]
    mats=np.stack([d['local'][span[:,None],js,:3,:3] for d in z],1)
    qu=Rotation.from_matrix(mats.reshape(-1,3,3)).as_quat().reshape(len(span),len(z),len(js),4)
    sign=np.where((qu*qu[:,:1]).sum(-1)<0,-1,1);qu=(qu*sign[...,None]*weights[:,:,None,None]).sum(1)
    base['local'][span[:,None],js,:3,:3]=Rotation.from_quat(qu.reshape(-1,4)).as_matrix().reshape(len(span),len(js),3,3)
    ev['candidate_sequence']=[methods[i] for i in states]
    ev['after']=audit(fk(base['local'],h['parents'],base['world_transform']),sk,field,b,e,1)
    print(k,si,round(vld.max(1).mean(),3),ev['after'],flush=True)
 out=c/'merged'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**base)
 cfg.update(worker=sha(out/'worker.npz'),candidate_hashes={n:sha(c/n/k/'worker.npz') for n in methods},selection_code=sha(Path(__file__)));(out/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__':
 for k in sys.argv[1:]:merge(Path.home()/'Documents/Codex/artifacts',k)

import sys
requested=[a for a in sys.argv[1:] if a.startswith('pour_water')]
"""Blend the wrap into acquisition, lock it to the tilting handle, then open on release."""
from handle import load as context, measure,here,run
import sys
sys.path.insert(0,str(run/'a1-all-grasps'))
from lock import *
from parcel_contact_smooth import mix
from grade import limits
from handle import measure,here
import os
v=os.getenv('HANDLE_VARIANT','handle_enclosure')
def bake(k):
    c=context(k);z,G,wr,js,O,ev,sk,s=[c[x] for x in ('z','g','wr','js','O','ev','sk','s')];b=ev['start'];e=ev['end_exclusive'];W=G[:,wr];N=len(W);fr=np.arange(N);base=z['local'];C=np.load(here/k/'candidates.npz');w=ease((fr-b+45)/43)*ease((e+32-fr)/32)
    samples=np.unique(np.r_[b,np.linspace(b,e-1,18).astype(int),e-1]);qids=[names.index(s+'_'+n) for n in ('Upperarm','Forearm','Hand')]+js.flatten().tolist()
    def candidate(i,advance=0):
        rel=np.eye(4);rel[:3,:3]=C['wrist_rot'][i];rel[:3,3]=C['wrist_mm'][i]*.001;desired=O@rel
        # Follow the original hand away from the handle after release, retaining the fitted offset while blending.
        delta=np.linalg.inv(W)@desired;delta[e:]=delta[e-1];delta[:b]=delta[b]
        dest=W@delta;dest[:,:3,:3]=mix(W[:,:3,:3],dest[:,:3,:3],w);dest[:,:3,3]=W[:,:3,3]+(dest[:,:3,3]-W[:,:3,3])*w[:,None]
        x=base.copy();ref=G
        if advance:
            cl,sh=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm')];u=unit(G[:,sh,:3,3]-G[:,cl,:3,3]);aim=unit(dest[:,:3,3]-G[:,sh,:3,3]);ax=unit(np.cross(u,aim));Q=R.from_rotvec(ax*(np.deg2rad(advance)*w)[:,None]).as_matrix()
            x[:,cl,:3,:3]=G[:,prior['parents'][cl],:3,:3].transpose(0,2,1)@Q@G[:,cl,:3,:3];ref=fk(x,prior['parents'],z['world_transform'])
        realize(x,ref,s,dest);fingers(x,js.ravel(),C['finger'][i].reshape(15,3,3),w);return x
    def frame(g,i):
        pts=sk.points(g[i]);p=(pts-O[i,:3,3]*1000)@O[i,:3,:3];return measure(p,c)
    best=None;rank=[]
    for i in range(len(C['sets'])):
      for adv in [0,5,10]:
        x=candidate(i,adv);g=fk(x,prior['parents'],z['world_transform']);ms=[frame(g,f) for f in samples]
        pre=np.unique(np.r_[np.arange(b-42,b,3),np.arange(e,min(e+32,N),3),samples])
        cross=sum(bool(crossings(sk.points(g[f]),sk,g[f],s)) for f in pre)
        ang=np.rad2deg(R.from_matrix((prior['rest'][qids,:3,:3].transpose(0,2,1)@x[:,qids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(N,-1);over=np.maximum(0,ang-[limits(names[j])[0] for j in qids]).max()
        pa,di,inn,dep=[np.array([m[n] for m in ms]) for n in ['palm_mm2','digits','inner_digits','penetration']]
        loss=2000*cross+50*over+35*max(0,dep.max()-2.6)**2+75*(pa<8).mean()+25*np.maximum(0,4-inn).mean()+60*np.maximum(0,5-di).mean()-.19*np.minimum(pa,220).mean()
        rank.append((round(loss,2),i,adv,cross,round(over,1),round(pa.min(),1),round(inn.mean(),1),round(dep.max(),1)))
        if best is None or loss<best[0]:best=loss,i,adv,x
    loss,i,advance,x=best;print(k,sorted(rank)[:4],flush=True);dst=folder/v/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=x));g=fk(x,prior['parents'],z['world_transform'])
    result={}
    for name,gs in [('before',G),('after',g)]:
        rows=[frame(gs,f) for f in range(b,e)];result[name]={}
        for n in rows[0]:
            vals=[float(u[n]) for u in rows];result[name][n]=dict(min=round(min(vals),2),median=round(float(np.median(vals)),2),max=round(max(vals),2))
        result[name]['simultaneous']=sum(m['palm_mm2']>8 and m['inner_digits']>=3 and m['thumb']>=3 for m in rows)
    config=dict(key=k,side=s,start=b,end_exclusive=e,source=specs[k]['input']['worker'],parent_sha256=sha(Path(specs[k]['input']['worker'])),worker_sha256=sha(dst/'worker.npz'),candidate=i,shoulder_advance_deg=advance,wrist_ref_rotation=C['wrist_rot'][i].tolist(),wrist_ref_mm=C['wrist_mm'][i].tolist(),digit_rotations=C['finger'][i].tolist(),targets_mm=C['targets'][i].tolist(),measurement=result,geometry_sha256=sha(c['d']/'field.npz'),handle_sections_sha256=sha(run/'a1-pour-grip'/k/'feature.npz'),scripts={n:sha(here/n) for n in ('handle.py','fit.py','bake.py')})
    (dst/'config.json').write_text(json.dumps(config));print(result,flush=True)
if __name__=='__main__':
    for k in requested:bake(k)

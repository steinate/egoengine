"""Join the least-colliding observed solutions for each hand, with smooth native rotational transitions."""
from fit_surface import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import maximum_filter1d

def smooth(a,sigma):
    q=R.from_matrix(a.reshape(-1,3,3)).as_quat().reshape(a.shape[:-2]+(4,));q[1:]*=np.cumprod(np.where((q[:-1]*q[1:]).sum(-1)<0,-1.,1.),axis=0)[...,None]
    q=gaussian_filter1d(q,sigma,axis=0,mode='nearest');return R.from_quat(q.reshape(-1,4)).as_matrix().reshape(a.shape)
def get_mask(r,d,side,other):
    n=r['frames'];mask=np.zeros(n);k=r['key']
    ev=read(d/'result'/(k+'.json'))['events'];on=read(d/'onsets'/(k+'.json'));fh=d/'housing'/(k+'.json');hs=read(fh)['events'] if fh.exists() else [{}]*len(ev)
    for e,t,h in zip(ev,on,hs):
        if e['side']!=side:continue
        for name,rs,weight in [('target',e['penetr'],10),('shell',h.get('ranges',[]),13),('gap',e['gap'],12),('second',e['two_gap'],7),('early',t['early'],20),('elbow',e['elbow'],1)]:
            for a,b in rs:mask[a:b+1]+=weight
    for part,event in read(d/'body'/(k+'.json')).items():
        if part.startswith(side):
            for a,b in event['ranges']:mask[a:b+1]+=8
    table=read(d/'tablemesh'/(k+'.json'))
    for a,b in table.get(side,[]):mask[a:b+1]+=10
    return mask
def build(r,dirs):
    k=r['key'];v=r['recorded_view'];meta=r['config']['views'][v]['input'];version=read(root/'keys.json')[k];parent=run/(version if version!='baseline' else 'a1-grasp-audit-1126');others=[run/d for d in dirs];data=[]
    for d in [parent,*others]:
        p=Path(meta['worker']) if d.name=='a1-grasp-audit-1126' else d/'smooth'/k/'worker.npz'
        if not (d/'scores'/(k+'.json')).exists() and d!=parent:continue
        data.append((d,p,dict(np.load(p))))
    source=data[0][1];src=data[0][2];x=src['local'].copy();N=len(x);old=x.copy();save={};rec=[]
    for side in 'LR':
        js=[i for i,n in enumerate(names) if n.startswith(side+'_') and (n[2:] in ('Upperarm','Forearm','Hand','Clavicle') or n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'))]
        scores=np.stack([get_mask(r,d,side,None) for d,p,z in data])
        # Prefer a parent's action outside flagged intervals and prefer longer continuous corrections over frame-level toggles.
        cost=gaussian_filter1d(scores,3.,axis=1)+np.arange(len(data))[:,None]*.025
        prev=cost[:,0];back=[];switch=6*(1-np.eye(len(data)))
        for f in range(1,N):
            q=prev[:,None]+switch;j=q.argmin(0);back.append(j);prev=q[j,np.arange(len(data))]+cost[:,f]
        state=[prev.argmin()]
        for j in back[::-1]:state.append(j[state[-1]])
        ix=np.array(state[::-1]);oldr=old[:,js,:3,:3];rv=np.zeros((N,len(js),3));weights=[]
        for i,(d,p,z) in enumerate(data[1:],1):
            active=ix==i;extend=maximum_filter1d(active,21);ext=gaussian_filter1d(extend.astype(float),3.2)
            weights.append(ext)
        if weights:
            weights=np.array(weights);weights/=np.maximum(1,weights.sum(0))[None]
            for i,weights_i in enumerate(weights,1):
                zz=data[i][2]['local'][:,js,:3,:3];diff=R.from_matrix((oldr.transpose(0,1,3,2)@zz).reshape(-1,3,3)).as_rotvec().reshape(N,len(js),3)
                rv+=diff*weights_i[:,None,None]
            xx=oldr@R.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(oldr.shape)
            # Filter the corrective motion on the sphere, avoiding peaks at local switches.
            smooth_all=smooth(xx,3.9);w=gaussian_filter1d(maximum_filter1d(np.max(weights,axis=0),17),2)
            delta=R.from_matrix((xx.transpose(0,1,3,2)@smooth_all).reshape(-1,3,3)).as_rotvec().reshape(N,len(js),3)
            x[:,js,:3,:3]=xx@R.from_rotvec((delta*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(xx.shape)
        save[side]=ix
        rec.append(dict(side=side,versions=[d.name for d,p,z in data],state_intervals={d.name:runs(ix==i,np.arange(N)) for i,(d,p,z) in enumerate(data)}))
    cfg=read((parent if version!='baseline' else run/'a1-contact-refit')/'smooth'/k/'config.json')
    write_task(r,source,cfg,src,x,np.load(meta['worker'])['local'],rec,save)
if __name__=='__main__':
    for k in jobs:build(next(r for r in rows if r['key']==k),read(root/'sources.json'))

import os
"""Select and smooth compatible IK branches separately for each hand and material event."""
from trajectory import *
def spans_cost(out,seq,v):
    for a,b in seq:out[a:b+1]+=v
def sequence(k):
    output=os.environ.get('GRIP_SEQUENCE_OUTPUT','sequence')
    extra=('sequence','templates','axial') if output!='sequence' else ()
    variants=[v for v in (('before','after','locked','refined','polished','finalfit','trajectory')+extra) if (folder/'gates'/v/(k+'.json')).exists() and (folder/v/(k+'.json')).exists()]
    if any(not check(k,v) for v in variants):return
    row=specs[k];original=dict(np.load(row['input']['worker']));x=original['local'].copy();N=len(x);num=len(variants)
    paths=[Path(row['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz' for v in variants]
    data=[np.load(p)['local'] for p in paths];global_pose=[fk(xx,prior['parents'],original['world_transform']) for xx in data];rec={}
    for s in 'LR':
        idx=[names.index(s+'_'+b) for b in ('Clavicle','Upperarm','Forearm','Hand')]+[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        rest=prior['rest'][idx,:3,:3];lim=[limits(names[j])[0] for j in idx];E=np.zeros((N,num));wrist=[];fingers0=[]
        for i,v in enumerate(variants):
            d=read(folder/v/(k+'.json'));g=read(folder/'gates'/v/(k+'.json'));q=E[:,i];q+=.006*(i+1)
            for f,pairs in d['cross'][s]:q[f]+=320*len(pairs)
            for e in d['events']:
                if e['side']!=s:continue
                q[getbad(e)]+=100;ge=g['events'][e['index']];spans_cost(q,ge['penetration'],150)
                if ge['early_motion'] is not None:q[ge['early_motion']]+=150
            spans_cost(q,g['table'].get(s,[]),110)
            mats=data[i][:,idx,:3,:3]
            ex=np.rad2deg(R.from_matrix((rest.transpose(0,2,1)@mats).reshape(-1,3,3)).magnitude()).reshape(N,len(idx))-lim
            q+=np.where(ex.max(1)>1,100+ex.max(1),0)
            world=global_pose[i];wrist.append(world[:,idx[3],:3,3]);fingers0.append(world[:,:,:3,3][:,idx[4::3]])
        W=np.array(wrist).transpose(1,0,2);F=np.array(fingers0).transpose(1,0,2,3)
        back=[];cost=E[0].copy()
        for f in range(1,N):
            delta=np.linalg.norm(W[f-1,:,None]-W[f,None,:],axis=2)*1000
            geom=np.linalg.norm(F[f-1,:,None]-F[f,None,:],axis=3).max(2)*1000
            trans=(.35*delta+.20*geom+30)*(1-np.eye(num));mat=cost[:,None]+trans
            ind=np.argmin(mat,axis=0);back.append(ind);cost=mat[ind,np.arange(num)]+E[f]
        path=[int(cost.argmin())]
        for ind in back[::-1]:path.append(int(ind[path[-1]]))
        path=np.array(path[::-1]);weights=gaussian_filter1d(np.eye(num)[path],1.6,axis=0,mode='nearest')
        best=np.stack(data)[path,np.arange(N)][:,idx,:3,:3];blend=np.zeros((N,len(idx),3))
        for i,val in enumerate(data):
            local=val[:,idx,:3,:3];rv=R.from_matrix((best.transpose(0,1,3,2)@local).reshape(-1,3,3)).as_rotvec().reshape(N,len(idx),3)
            blend+=rv*weights[:,i,None,None]
        x[:,idx,:3,:3]=best@R.from_rotvec(blend.reshape(-1,3)).as_matrix().reshape(best.shape)
        rec[s]=[dict(source=v,intervals=runs(path==i,np.arange(N))) for i,v in enumerate(variants) if np.any(path==i)]
    out=folder/output/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(original,local=x))
    cfg=dict(source=row,segments=rec,source_worker_sha256={v:sha(p) for v,p in zip(variants,paths)},solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,flush=True)
def safe_seq(k):
    try:sequence(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_seq,args or [k for k in specs if not k.startswith('pour_')]))

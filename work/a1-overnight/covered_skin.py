"""Resolve covered torso/upper-arm vertices against their native garment using local closest outer-shell contact planes."""
from sleeve_shell import *
VAR='overnight_tailored_jacket'
def solve(k=K):
    source=worker_path(k,VARIANT);z=dict(np.load(source));_,_,G,skin,layers,stage=setup(k);body=layers['CC_Base_Body'];jacket=layers['Field_Jacket'];n=len(G)
    native=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
    skeleton=UsdSkel.Skeleton(native.GetPrimAtPath('/Worker/Worker'));cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(native.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
    q=cache.GetSkinningQuery(native.GetPrimAtPath(str(body[0].GetPath())[6:]));ix,w=q.ComputeJointInfluences();w=np.asarray(w).reshape(-1,q.GetNumInfluencesPerComponent());ix=np.asarray(ix).reshape(w.shape);J=[str(j).split('/')[-1] for j in q.GetJointOrder() or skeleton.GetJointsAttr().Get()]
    weight=lambda matches:(np.array(matches)[ix]*w).sum(1)
    groups={s:weight([name.startswith(s+'_Upperarm') or name==s+'_Clavicle' for name in J]) for s in 'RL'}
    groups['chest']=weight([name.startswith('Spine') for name in J]);active=np.max(list(groups.values()),axis=0)>.15
    ids=np.flatnonzero(active);bt=body[2];bt=bt[active[bt].all(1)]
    indirect=np.stack([np.mean(np.stack(list(groups.values()))[:,bt],axis=2).argmax(0)]);tc=indirect.ravel();parts=np.stack(list(groups.values())).argmax(0)
    tr=jacket[2];raw=[];peak=[];chestaxes=shape['chest']
    for f in range(n):
        skin(f);P=coords(body);jj=coords(jacket);jj[z['jacket_vertex_ids']]+=z['jacket_local_offsets'][f]@jacket[1][:3,:3].T
        sc=objtree(jj,tr);p=P.copy();planes={}
        for tag,s in enumerate(('R','L','chest')):
            u=G[f,names.index('Spine02' if s=='chest' else s+'_Upperarm'),:3,3];axis=(G[f,spine,:3,:3]@chestaxes.T)[:,2] if s=='chest' else G[f,names.index(s+'_Forearm'),:3,3]-u
            planes[tag]=(u,axis,s)
        for it in range(5):
            verts=np.r_[ids,bt[:,0]];cent=np.r_[p[ids],p[bt].mean(1)];labels=np.r_[parts[ids],tc];d=np.zeros_like(cent)
            for tag,(u,ax,s) in planes.items():
                hit=labels==tag;v=cent[hit]-u;t=(v@ax)/(ax@ax);d[hit]=unit(v-(t if s=='chest' else t.clip(0,1))[:,None]*ax)
            result=sc.cast_rays(tensor(np.c_[cent+.055*d,-d]),nthreads=2);dep=result['t_hit'].numpy()-.055
            need=(dep>-.0003)&(dep<.021)
            if not need.any():break
            # The larger corrections are limited to vertices with proximal skin weights. All hands/forearms stay untouched.
            delta=np.zeros_like(p);weight0=np.zeros(len(p));extent=np.zeros(len(p))
            def collect(vid,mask,nr,gap):
                for vs in vid.T:
                    np.add.at(delta,vs[mask],nr[mask]*gap[mask,None]);np.add.at(weight0,vs[mask],gap[mask]);np.maximum.at(extent,vs[mask],gap[mask])
            gap=np.where(need,np.maximum(0,dep+.0012),0.);collect(ids[:,None],need[:len(ids)],-d[:len(ids)],gap[:len(ids)]);collect(bt,need[len(ids):],-d[len(ids):],gap[len(ids):]);sel=(weight0>0)
            step=delta[sel]/np.maximum(weight0[sel,None],1e-10)*extent[sel,None];p[sel]+=step
            diff=p-P;diff*=np.minimum(1,.0175/np.maximum(np.linalg.norm(diff,axis=1),1e-8))[:,None];p=P+diff
        raw.append(((p[ids]-P[ids])@np.linalg.inv(body[1][:3,:3]).T).astype('f4'));peak.append(np.linalg.norm(p-P,axis=1).max())
    raw=np.stack(raw);used=np.flatnonzero(np.linalg.norm(raw,axis=2).max(0)>1e-5);raw=raw[:,used];ids=ids[used]
    smooth=gaussian_filter1d(raw,.75,axis=0);mag=np.linalg.norm(raw,axis=2,keepdims=True)
    smooth*=np.maximum(mag,np.linalg.norm(smooth,axis=2,keepdims=True))/np.maximum(np.linalg.norm(smooth,axis=2,keepdims=True),1e-7)
    out=folder/VAR/k;out.mkdir(exist_ok=True,parents=True);z.update(covered_skin_ids=ids.astype('i4'),covered_skin_offsets=smooth.astype('f4'));np.savez_compressed(out/'worker.npz',**z)
    cfg=read(source.with_name('config.json'));cfg.update(parent=VARIANT,parent_sha256=sha(source),worker_sha256=sha(out/'worker.npz'))
    cfg['jacket_fit'].update(underlayer_solver_sha=sha(__file__),covered_skin_vertices=len(ids),max_underlayer_mm=max(peak)*1000,underlayer_regions=['spine','upper arms','clavicles'])
    (out/'config.json').write_text(json.dumps(cfg));print(k,'covered vertices',len(ids),max(peak)*1000,flush=True)
if __name__=='__main__':solve()

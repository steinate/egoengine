"""Resolve upper-arm skin against the native jacket sleeve in its anatomical radial frame."""
from jacket_clearance import *
from render_jacket import fitted
V2='overnight_garment_fit'
def upper_arm_fit(k=K):
    source=worker_path(k,VARIANT);z=dict(np.load(source));_,_,G,skin,layers,stage=setup(k);jacket=layers['Field_Jacket'];body=layers['CC_Base_Body']
    native=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'))
    skel=UsdSkel.Skeleton(native.GetPrimAtPath('/Worker/Worker'));joints=skel.GetJointsAttr().Get();cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(native.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate)
    def weights(layer,s):
        prim=native.GetPrimAtPath(str(layer[0].GetPath())[6:]);q=cache.GetSkinningQuery(prim);ix,w=q.ComputeJointInfluences();w=np.asarray(w).reshape(-1,q.GetNumInfluencesPerComponent());ix=np.asarray(ix).reshape(w.shape);J=[str(j).split('/')[-1] for j in q.GetJointOrder() or joints]
        return (np.array([j.startswith(s+'_Upperarm') or j==s+'_Clavicle' for j in J])[ix]*w).sum(1)
    bw={s:weights(body,s) for s in 'RL'};jw={s:weights(jacket,s) for s in 'RL'};patches=[];n=len(G)
    for s in 'RL':
        btri=body[2][bw[s][body[2]].mean(1)>.17];jtri=jacket[2][jw[s][jacket[2]].mean(1)>.09]
        patches.append((s,btri,jtri,np.unique(btri)))
    ids0=z['jacket_vertex_ids'];delta=z['jacket_local_offsets'];raw=[];diag=[]
    for f in range(n):
        skin(f);P=coords(body);J=coords(jacket);original=J.copy();J[ids0]+=delta[f]@jacket[1][:3,:3].T
        edges=np.concatenate([jacket[2][:,[0,1]],jacket[2][:,[0,2]],jacket[2][:,[1,2]],cKDTree(J).query_pairs(.009,output_type='ndarray')]);left,right=np.concatenate((edges,edges[:,::-1])).T
        for s,btri,jtri,bverts in patches:
            u=G[f,names.index(s+'_Upperarm'),:3,3];e=G[f,names.index(s+'_Forearm'),:3,3];axis=e-u
            def outward(pt):
                d=pt-u;return unit(d-np.clip(d@axis/(axis@axis),0,1)[:,None]*axis)
            pts=np.r_[P[bverts],P[btri].mean(1)];directions=outward(pts);jdir=outward(J)
            rays=tensor(np.c_[pts+.08*directions,-directions]);shift=np.zeros(len(J))
            for it in range(7):
                sc=objtree(J+shift[:,None]*jdir,jtri);res=sc.cast_rays(rays,nthreads=2);dh=res['t_hit'].numpy()-.08
                hit=(dh>-.0004)&(dh<.026)
                if not hit.any():break
                faces=jtri[res['primitive_ids'].numpy()[hit].astype(int)];change=np.zeros(len(J))
                for h in faces.T:np.maximum.at(change,h,np.maximum(0,dh[hit]+.0014))
                for h in range(4):np.maximum.at(change,right,.64*change[left])
                shift=np.minimum(.027,shift+change*np.minimum(1.,jw[s]*4.))
            J+=shift[:,None]*jdir
        local=(J-original)@np.linalg.inv(jacket[1][:3,:3]).T;raw.append(local.astype('f4'))
        diag.append(float(np.linalg.norm(J-original,axis=1).max())*1000)
    raw=np.stack(raw);ids=np.flatnonzero(np.max(np.linalg.norm(raw,axis=2),axis=0)>1e-6);raw=raw[:,ids]
    # Keep impulse-free blend weights while retaining the minimum shell displacement of each frame.
    mag=np.linalg.norm(raw,axis=2,keepdims=True);smooth=gaussian_filter1d(raw,1.,axis=0)
    smooth*=np.maximum(mag,gaussian_filter1d(maximum_filter1d(mag,3,axis=0),.8,axis=0))/np.maximum(np.linalg.norm(smooth,axis=2,keepdims=True),1e-8)
    out=folder/V2/k;out.mkdir(exist_ok=True,parents=True);z.update(jacket_vertex_ids=ids.astype('i4'),jacket_local_offsets=smooth.astype('f4'));np.savez_compressed(out/'worker.npz',**z)
    cfg=read(source.with_name('config.json'));cfg.update(parent=VARIANT,parent_sha256=sha(source),worker_sha256=sha(out/'worker.npz'));cfg['jacket_fit'].update(sleeve_solver_sha=sha(__file__),max_shell_offset_mm=max(diag))
    (out/'config.json').write_text(json.dumps(cfg));print('jacket vertices',len(ids),'maximum mm',max(diag),flush=True)
if __name__=='__main__':upper_arm_fit()

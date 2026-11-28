"""Joint-limit and torso-clear reach while preserving the native opposing finger patches on the matched stove."""
from registered_stove_grip import bind
from girdle_trajectory import *
from knob_skin import measure
from lock import ease
from render_queue import render
V='overnight_stove_stance'
def run_task(k):
    tri,T,override=bind(k);e=specs[k]['windows'][0];s=e['side'][0].upper();parent='overnight_matched_stove' if s=='R' else 'overnight_matched_knob_reach';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];world=z['world_transform'];G=fk(x,prior['parents'],world);fr=np.arange(len(x));a,b=e['start'],e['end_exclusive'];wt=ease((fr-a+35)/35)*ease((b+22-fr)/23);root=int(np.flatnonzero(prior['parents']<0)[0]);mat=world if world.ndim==2 else world[0];base=np.load(specs[k]['input']['worker'])['local'];before=mat[:3,:3]@(x[0,root,:3,3]-base[0,root,:3,3]);ids=[names.index(s+'_'+l) for l in ('Clavicle','Upperarm','Forearm','Hand')];sk=skins[s];w=ids[-1];A=G[a,ids[1],:3,3];d=unit((G[a,w,:3,3]-A)*[1,1,0]);side=np.array([-d[1],d[0],0.]);shift0=x.copy();initial=project(shift0,G,world,s,True,wt,True,steps=410);ref=np.asarray(initial['stance_translation_m']);best=None
    candidates=[ref,np.zeros(3),ref+.05*d,ref-.05*d,ref+.04*side,ref-.04*side,ref+[0,0,.05],ref-[0,0,.06],d*.09+[0,0,-.045],-.09*d,ref+side*.07-d*.045+[0,0,.055]]
    for move in candidates:
        if np.linalg.norm(before+move)>.245:continue
        y=x.copy();diag=project(y,G,world,s,True,wt,True,forced_shift=move,steps=360)
        g=fk(y,prior['parents'],world);ex=float(np.maximum(0,np.rad2deg(R.from_matrix((prior['rest'][ids,:3,:3].transpose(0,2,1)@y[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(x),-1)-[limits(names[j])[0] for j in ids]).max());body=float(clearance([mesh_model(s,'forearm'),mesh_model(s,'hand')],g,s).min());opp=0;deep=0;tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
        for f in np.linspace(a,b-1,min(29,b-a),dtype=int):
            P=sk.points(g[f]);M=np.linalg.inv(T[f]);opp+=int(not contact(P,sk,tree,M,'opposition')[0]);depth=-1000*tree.compute_signed_distance(tensor(P*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min();deep=max(deep,depth)
        rank=(int(ex>.05)+int(body<-21)+int(opp>0)+int(deep>4),opp+3*ex+max(0,-8-body)+3*max(0,deep-3)+.4*diag['max_wrist_error_mm'])
        print(k,np.round(move,3),rank,body,ex,flush=True)
        if best is None or rank<best[0]:best=rank,y,dict(projection=diag,move_m=move.tolist(),total_m=(before+move).tolist(),geometry=[ex,body,opp,float(deep)])
        if rank[0]==0:break
    rank,y,recipe=best;dest=folder/V/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=y));(dest/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha=sha(src),worker_sha256=sha(dest/'worker.npz'),scene_override=override,root_offset_m=recipe['total_m'],solver_sha=sha(__file__),recipe=recipe)))
    evaluate(k,V);assess((V,k));result=measure(k,V);print(k,summarize(k,V)['geometry_reasons'],result['trials']['1000-0.65-hand1'],flush=True);render(k,V)

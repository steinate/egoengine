"""A collision-checked precontact and postrelease reach from a validated native resting arm."""
from qualification import *
from lock import realize,ease,R
from appliance import shell,audit
from appliance_witness import cross,check
from door_pressure import measure,geometry
from grade import limits
from render_queue import render
V='overnight_unloaded_detour'
def fit(k='close_the_microwave_right_arm',parent='overnight_hinge_impedance'):
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];n=len(x);G=fk(x,prior['parents'],z['world_transform']);e=specs[k]['windows'][0];s=e['side'][0].upper();a,b=e['start'],e['end_exclusive'];fr=np.arange(n);sk=skins[s];w=names.index(s+'_Hand');W=G[:,w]
    joints=[j for j,nm in enumerate(names) if nm.startswith(s+'_') and (nm[2:] in ('Clavicle','Upperarm','Forearm','Hand') or any(nm[2:].startswith(h) for h in DIGITS))]
    donors=[]
    for kk,ss in specs.items():
        if kk==k or not ss['windows'] or any(ee['side'][0].upper()==s for ee in ss['windows']):continue
        file=worker_path(kk,plan[kk]['variant'])
        if not file.is_file():continue
        idle=np.load(file)['local'][0,joints,:3,:3];u=x[:1].copy();u[0,joints,:3,:3]=idle;g0=fk(u,prior['parents'],z['world_transform'])[0];d0=g0[w,:3,3]-g0[names.index(s+'_Upperarm'),:3,3]
        if d0[2]<-.30 and np.linalg.norm(d0[:2])<.30:donors.append((np.linalg.norm(d0[:2]),kk,idle))
        if len(donors)>=4:break
    if not donors:raise RuntimeError('No verified same-side resting arm')
    geom=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(geom,e,z);body,B=shell(k);_,truth,S,c,Q,fields,width,error=geometry(k)
    tri=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(tri[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0);table=np.array(tables[k]['corners']);from scipy.spatial import ConvexHull
    eq=ConvexHull(table[:,:2]).equations;top=np.median(table[:,2]);sam=np.unique(np.r_[np.arange(0,a,2),np.arange(b,n,4),b-1,b,b+1,n-1]);sample=sk.points(G[0]);L=names.index(s+'_Forearm');el=G[a,L,:3,3]-W[a,:3,3];el[2]=0;el=unit(el);best=None
    for cost,don,idle in sorted(donors,key=lambda r:r[0])[:2]:
        for height in (.045,.100,.170):
            for dr in (el,Q[:,1],-Q[:,1],unit(el+[0,0,1.5]),Q[:,0],-Q[:,0]):
                # Transition via a clear waypoint before rotating the elbow into the resting posture.
                for length in (.075,.16):
                    y=x.copy();goal=W.copy()
                    for f in fr:
                        if a<=f<b:continue
                        anchor=a if f<a else b-1;u=np.clip((a-f)/max(1,a) if f<a else (f-b+1)/37,0,1)
                        t=ease(np.asarray([u]))[0];A=x[anchor,joints,:3,:3];y[f,joints,:3,:3]=A@R.from_rotvec(R.from_matrix(A.transpose(0,2,1)@idle).as_rotvec()*t).as_matrix()
                    gg=fk(y,prior['parents'],z['world_transform']);goal=gg[:,w].copy()
                    for seg,anchor,ts in [(fr[:a],a,(a-fr[:a])/max(1,a)),(fr[b:],b-1,(fr[b:]-b+1)/37)]:
                        u=ease(np.clip(ts,0,1));rest=goal[0 if anchor==a else -1,:3,3]
                        bump=(np.sin(np.pi*u)**1.3)[:,None];goal[seg,:3,3]=(1-u[:,None])*W[anchor,:3,3]+u[:,None]*rest+bump*(length*dr+[0,0,height])
                    realize(y,gg,s,goal);y[a:b]=x[a:b];g=fk(y,prior['parents'],z['world_transform']);loss=0.;peak=0.;cross_f=0
                    for f in sam:
                        p=sk.points(g[f])*.001;sc,M=tar(f)
                        dt=1000*np.minimum(-(p[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-p[:,2]).max();loss+=max(0,dt-1)**2;peak=max(peak,dt)
                        for tree,M in ((sc,M),(body,B[f])):
                            vv=p@M[:3,:3].T+M[:3,3];hit=cross(tree,vv,edges,.65)
                            if hit:
                                score=max(x[1] for x in hit);loss+=len(hit)*.27+score**2;cross_f+=1;peak=max(peak,score)
                    acc=np.linalg.norm(np.diff(g[:,w,:3,3],n=2,axis=0),axis=1)*1000;loss+=3*np.quantile(acc,.99)+7*peak+.2*acc.max()
                    if best is None or loss<best[0]:best=loss,y,dict(idle_task=don,height=height,direction=dr.tolist(),length=length,unloaded_sample_crossings=cross_f,sample_peak_mm=peak)
    _,y,recipe=best;dst=folder/V/k;dst.mkdir(exist_ok=True,parents=True);assert np.array_equal(x[a:b],y[a:b]);np.savez_compressed(dst/'worker.npz',**dict(z,local=y));cfg=read(src.with_name('config.json'));cfg.update(parent=parent,parent_sha=sha(src),solver_sha=sha(__file__),worker_sha256=sha(dst/'worker.npz'),unloaded_route=recipe);(dst/'config.json').write_text(json.dumps(cfg))
    evaluate(k,V);assess((V,k));audit(k,V);check(k,V);q=summarize(k,V);print(k,recipe,q['geometry_reasons'],measure(k,V),flush=True)
    if not q['geometry_reasons']:render(k,V)
if __name__=='__main__':fit()

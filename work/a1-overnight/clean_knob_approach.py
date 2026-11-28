"""Remove premature cap contact, preserving the registered load phase and collision-free stance."""
from knob_working_stance import bind
from knob_skin import *
from knob_phase import simulator
from lock import realize,ease,fingers
from grade import limits
from render_queue import render
from scipy.spatial import ConvexHull
from scipy.stats import qmc
V='overnight_stove_settle'
def run_task(k):
    tri,T,override=bind(k);model=rig(k);e,truth,axis,c,radius,_,M,field=model;s=e['side'][0].upper();a,b=e['start'],e['end_exclusive'];parent='overnight_stove_stance';src=worker_path(k,parent);z=dict(np.load(src));base=z['local'];G=fk(base,prior['parents'],z['world_transform']);w=names.index(s+'_Hand');W=G[:,w];sk=skins[s];fr=np.arange(len(base));world=np.linalg.inv(M);n=len(fr);center=world[a,:3,:3]@c+world[a,:3,3];aw=world[a,:3,:3]@axis;aw*=np.sign((W[a,:3,3]-center)@aw) or 1;rad=unit(W[a,:3,3]-center-aw*((W[a,:3,3]-center)@aw));lat=np.cross(aw,rad);js=[names.index(s+'_'+dig+str(j)) for dig in DIGITS for j in (1,2,3)]
    # Preserve free-arm protection at startup using the arm just after the hand has cleared the tabletop.
    x=base.copy();palm=G[:,w,:3,3];ids=[names.index(s+'_'+j) for j in ('Clavicle','Upperarm','Forearm','Hand')]+js
    seed_frame=16;xx=x[:seed_frame+1,ids,:3,:3];desired=np.broadcast_to(x[seed_frame,ids,:3,:3],xx.shape);rv=R.from_matrix((xx.transpose(0,1,3,2)@desired).reshape(-1,3,3)).as_rotvec().reshape(len(xx),len(ids),3);m=ease((seed_frame-np.arange(seed_frame+1))/7);x[:seed_frame+1,ids,:3,:3]=xx@R.from_rotvec((rv*m[:,None,None]).reshape(-1,3)).as_matrix().reshape(xx.shape)
    G=fk(x,prior['parents'],z['world_transform']);W=G[:,w];points,area,sl=pad_points(k,z,G,M,35);sim=simulator(model,area,sl);aids=np.unique(np.r_[np.arange(0,a+1,2),a]);fb=abs(np.diff(truth))>np.deg2rad(.12);corn=np.array(tables[k]['corners']);eq=ConvexHull(corn[:,:2]).equations;h=float(np.median(corn[:,2]));joints=ids[:4]
    # Search a raised and splayed approach then enter the measured pinch vertically. Grasp-phase joints stay identical.
    def pose(par):
        begin,high,lateral,splay,finish,flank=par;start=a-round(begin);rm=ease((fr-start+16)/16)*(fr<a);des=W.copy();phase=ease((fr-(a-finish))/finish)
        pos=W[a,:3,3]+(1-phase[:,None])*aw*high+(1-ease((fr-start)/(begin-finish+1)))[:,None]*(rad*lateral+lat*flank)
        des[:,:3,3]+=(pos-W[:,:3,3])*rm[:,None];r=R.from_matrix(W[:,:3,:3].transpose(0,2,1)@W[a,:3,:3]).as_rotvec();des[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(r*rm[:,None]).as_matrix()
        y=x.copy();fingers(y,js,x[a,js,:3,:3],rm);fingers(y,js,prior['rest'][js,:3,:3],rm*splay*(1-phase));realize(y,G,s,des);assert np.array_equal(y[a:],base[a:]);return y
    draws=qmc.Sobol(6,scramble=True,seed=217).random_base2(7);pars=np.array([20,.010,-.035,0,6,-.034])+draws*np.array([48,.11,.09,.80,10,.067]);opts=[]
    for par in pars:
        y=pose(par);gg=fk(y,prior['parents'],z['world_transform']);p,area,sl=pad_points(k,z,gg,M,35);ang,hits,_=sim(p);de=np.rad2deg(ang-truth);pre=float(abs(de[:a+1]).max());rms=float(np.mean(de**2)**.5);term=float(abs(de[-1]));cov=float(hits[fb].mean())
        hand=np.stack([sk.points(q)*.001 for q in gg[aids]]);over=float(1000*np.maximum(0,np.minimum(-(hand[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),h-hand[:,:,2])).max());nj=np.rad2deg(R.from_matrix((prior['rest'][joints,:3,:3].transpose(0,2,1)@y[aids][:,joints,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(aids),-1);ex=float(np.maximum(0,nj-[limits(names[j])[0] for j in joints]).max());ac=float(np.percentile(np.linalg.norm(np.diff(gg[:,w,:3,3],n=2,axis=0),axis=1)*1000,99))
        rank=(int(pre>=2.9 or rms>=8 or term>=8 or cov<=.90)+int(over>3.2)+int(ex>1.1)+int(ac>11.9),2.5*pre+rms+term+50*(1-cov)+12*max(0,over-2)+4*ex+.4*ac)
        opts.append((rank,par,y,dict(pre=pre,rmse=rms,terminal=term,coverage=cov,table=over,excess=ex,acceleration=ac)))
    rank,par,y,cfg=min(opts,key=lambda t:t[0]);d=folder/V/k;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));cfg0=read(src.with_name('config.json'));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha=sha(src),worker_sha256=sha(d/'worker.npz'),scene_override=override,root_offset_m=cfg0['root_offset_m'],solver_sha=sha(__file__),approach=par.tolist(),screen=cfg,first_pose_donor_frame=seed_frame)))
    evaluate(k,V);assess((V,k));print(k,rank,cfg,summarize(k,V)['geometry_reasons'],measure(k,V,model)['trials']['1000-0.65-hand1'],flush=True);render(k,V)

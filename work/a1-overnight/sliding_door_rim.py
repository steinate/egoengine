"""Continue a left-hand opening on the same measured top rim while allowing a tangential material slide."""
from hinge_faces import geometry,appliance,appliance_witness
from registered_stove_grip import *
from scipy.ndimage import gaussian_filter1d
from scipy.stats import qmc
from render_queue import render
from grade import limits
VERSION='overnight_sliding_rim'
def solve(k='open_the_microwave_left_arm'):
    parent='locked';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);e,truth,S,c,Q,fields,width,_=geometry(k);a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();wr=names.index(s+'_Hand');W=G[:,wr];sk=skins[s];frame=np.arange(len(x));geo=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(geo,e,z);sc0,M0=tar(a)
    T=np.linalg.inv(np.stack([tar(f)[1] for f in frame]));M=np.linalg.inv(T);A=W.copy()
    # Radial tangent and its perpendicular within the moving door are registered to the fixed hinge.
    ur=np.stack([R.from_rotvec(Q[:,2]*angle).apply(Q[:,0]) for angle in truth]);az=Q[:,2];direction=(np.linalg.inv(S)[:,:3,:3]@ur[:,:,None])[:,:,0]
    samples=np.unique(np.r_[np.linspace(a,b-1,37,dtype=int),np.arange(235,min(b,259)),a,b-1]);joint=[names.index(s+'_'+n) for n in ('Upperarm','Forearm','Hand')];casing,CM=appliance.shell(k);fr=np.arange(len(x));badregion=(np.linalg.norm(np.diff(W[:,:3,3],n=2,axis=0),axis=1)>.018);where=np.flatnonzero(badregion)+1
    if not len(where):return
    left,right=where.min(),where.max();dtorso=G[:,names.index('Spine02'),:3,3];bank=[]
    # Finite pads must remain on the original real door surface and clear the fixed body and table.
    pars=qmc.Sobol(5,scramble=True,seed=131).random_base2(9);pars=np.array([.015,.4,-75.,-.025,-.015])+pars*np.array([.185,.55,150.,.05,.03])
    for delta,fraction,roll,along,lift in pars:
        win=ease((fr-left+50)/45)*ease((right+40-fr)/36);shiftW=W.copy();shiftW[:,:3,3]-=direction*delta*win[:,None]
        tangent=np.cross(np.broadcast_to(az,direction.shape),direction)
        pivot=G[:,names.index(s+'_Index3'),:3,3];twistR=R.from_rotvec(tangent*np.deg2rad(roll)*win[:,None]).as_matrix()
        shiftW[:,:3,3]+=(twistR@(W[:,:3,3]-pivot)[:,:,None])[:,:,0]-(W[:,:3,3]-pivot)+tangent*along*win[:,None]+az*lift*win[:,None]
        shiftW[:,:3,:3]=twistR@W[:,:3,:3];smooth=gaussian_filter1d(shiftW[:,:3,3],2.,axis=0);shiftW[:,:3,3]+=(smooth-shiftW[:,:3,3])*(fraction*win)[:,None]
        y=x.copy();realize(y,G,s,shiftW);g=fk(y,prior['parents'],z['world_transform']);ac=np.linalg.norm(np.diff(g[:,wr,:3,3],n=2,axis=0),axis=1)*1000;p99=np.quantile(ac,.99)
        if p99>16:continue
        miss=0;deep=0.;house=0.;dist=0.;es=0;good=0
        for f in samples:
            P=sk.points(g[f]);sc,m=tar(f);p=P*.001@m[:3,:3].T+m[:3,3];ds=sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy();deep=max(deep,-1000*ds.min());hh=P*.001@CM[f,:3,:3].T+CM[f,:3,3];house=max(house,-1000*casing.compute_signed_distance(tensor(hh[::3]),nthreads=1,nsamples=3).numpy().min()); opposed,count,gap=contact(P,sk,sc,m,'grasp');miss+=int(not opposed);good+=int(count>=2);dist+=min(12.,gap)
        exc=np.maximum(0,np.rad2deg(R.from_matrix((prior['rest'][joint,:3,:3].transpose(0,2,1)@y[:,joint,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(y),-1)-[limits(names[i])[0] for i in joint]).max()
        rank=(int(p99>12)+int(deep>3)+int(house>4)+int(miss>0)+int(exc>1),12*miss+5*max(0,deep-2)+5*max(0,house-2)+3*exc+p99+dist/len(samples))
        bank.append((rank,y,dict(inboard_shift_m=delta,smooth_fraction=fraction,tilt_deg=roll,lateral_m=along,vertical_m=lift,window=[int(left),int(right)],p99_mm_per_frame2=float(p99),missing_on_samples=int(miss),sample_count=len(samples),peak_moving_mm=float(deep),peak_static_mm=float(house))))
    if not bank:raise RuntimeError('no sufficiently smooth path along the native door')
    _,y,res=min(bank,key=lambda t:t[0]);d=folder/VERSION/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),slide=res)))
    evaluate(k,VERSION);assess((VERSION,k));appliance.audit(k,VERSION);appliance_witness.check(k,VERSION);print(k,res,summarize(k,VERSION)['geometry_reasons'],flush=True)
    if not summarize(k,VERSION)['geometry_reasons']:render(k,VERSION)

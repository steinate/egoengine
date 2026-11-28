"""Optimize cuff and hand clearance together in the measured aperture, keeping an opposed grasp on the sausage."""
from fit_surface import *
from scipy.optimize import least_squares
src_code=(root/'oven_grip_axis.py').read_text().split('def apply(')[0];exec(src_code)
fr=np.array([210,218,224,228,233,237,240,246,253,261,266,274]);sideax=unit(np.cross(axisfood,opposition));third=unit(np.cross(axisfood,sideax));basis=np.stack([axisfood,sideax,third])
def apply(fr,q):
    ww=rollweight[fr];L=Rotation.from_rotvec((basis.T@q[:3])[None]*ww[:,None]/100).as_matrix()
    RR=T[fr,:3,:3]@L@T[fr,:3,:3].transpose(0,2,1);cc=(T[fr,:3,:3]@C)+T[fr,:3,3];wp=g[fr,wrist,:3,3];tar=(RR@(wp-cc)[:,:,None])[...,0]+cc+(T[fr,:3,:3]@(basis.T@q[3:6]))*ww[:,None]/1000
    Y=x[fr].copy();reach(Y,g[fr],'R',tar-wp,RR@g[fr,wrist,:3,:3]);G1=fk(Y,prior['parents'],data['world_transform']);Q=Rotation.from_rotvec(unit(G1[:,wrist,:3,3]-G1[:,shoulder,:3,3])*(ww*q[6]/100)[:,None]).as_matrix()
    U=Q@G1[:,shoulder,:3,:3];F=Q@G1[:,elbow,:3,:3];Y[:,shoulder,:3,:3]=G1[:,parent,:3,:3].transpose(0,2,1)@U;Y[:,elbow,:3,:3]=U.transpose(0,2,1)@F;Y[:,wrist,:3,:3]=F.transpose(0,2,1)@G1[:,wrist,:3,:3];return Y
def cavity(P):
    front=(-.140-P[:,:,1])*1000;out=[]
    for ax,sg,bd in [(0,1,-.119),(0,-1,.114),(2,1,.794),(2,-1,.972)]:
        pen=(2.8-np.maximum(front,(P[:,:,ax]-bd)*sg*1000)).clip(0)
        out.append(np.sort(pen,axis=1)[:,-5:])
    return np.concatenate(out,axis=1)
def objective(q):
    Y=apply(fr,q);F=fk(Y,prior['parents'],data['world_transform']);M=F[:,jj[ix]];sleeve=(((M[:,:,:,:3,:3]@loc[ix][None,:,:,:,None])[...,0]+M[:,:,:,:3,3])*w[ix][None,:,:,None]).sum(2)
    hand=np.array([skin.points(v)*.001 for v in F]);hw=hand@it[fr,:3,:3].transpose(0,2,1)+it[fr,None,:3,3];d=food.compute_signed_distance(tensor(hw),nthreads=1,nsamples=3).numpy()*1000
    hold=fr<262;gap=np.stack([abs(d[:,ii]).min(1) for ii in skin.tip],1)
    return np.r_[cavity(sleeve).flatten()*2.4,cavity(hand).flatten()*2.4,np.minimum(np.sort(d,axis=1)[:,:8]-.65,0).flatten()*1.8,(gap[hold,0]-2.8).clip(0)*1.6,(np.sort(gap[hold,1:],axis=1)[:,0]-2.8).clip(0)*1.6,q*np.array([.05,.05,.05,.03,.08,.08,.11])]
def jac(q):
   out=objective(q);delta=np.array([.18,.18,.18,.09,.09,.09,.22]);return np.column_stack([(objective(q+step)-out)/h for step,h in zip(np.diag(delta),delta)])
par=read(root/'search.json');res=least_squares(objective,np.asarray(par['initial'],dtype=float),jac=jac,bounds=([-110,-110,-110,-48,-16,-16,-55],[110,110,110,48,16,16,55]),max_nfev=55,xtol=.001,ftol=.00007)
q=res.x;resx=x.copy();take=np.flatnonzero(rollweight>0);resx[take]=apply(take,q);write_task(r,src,cfg,data,resx,np.load(m['worker'])['local'],[{'torque_free_pose_parameters':q.tolist(),'residual':float(res.cost),'frames':fr.tolist()}],{'weight':rollweight,'solution':q});print(q,res.cost,flush=True)

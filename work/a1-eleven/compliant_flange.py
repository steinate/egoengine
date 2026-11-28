"""Smooth the arm in SO(3), then refit the native gripping digits against both measured flange faces."""
from fit_surface import *
from scipy.optimize import least_squares
from scipy.sparse import diags,kron,csr_matrix
from scipy.spatial.transform import Rotation as R
def smooth(Q,sigma):
    quat=R.from_matrix(Q.reshape(-1,3,3)).as_quat().reshape(*Q.shape[:-2],4);quat[1:]*=np.cumprod(np.where(np.sum(quat[1:]*quat[:-1],-1)<0,-1,1),axis=0)[...,None]
    return R.from_quat(gaussian_filter1d(quat,sigma,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(Q.shape)
def so3(v):return R.from_rotvec(np.deg2rad(v).reshape(-1,3)).as_matrix().reshape(*v.shape[:-1],3,3)
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views']['tasks']['input'];parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].astype(np.float64);oldg=fk(x,prior['parents'],z['world_transform']);opt=read(root/'options.json')
    geom=np.load(run/'a1-contact-refit-v93/authored-frame.npz');A=geom['basis'];h=geom['hinge'];inv=np.linalg.inv(geom['target_to_world'])
    event=cfg['interaction_windows'][0];a,b=event['start'],event['end_exclusive'];g0=oldg[a];skin=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L')
    arm=[names.index(i) for i in ('Spine01','L_Clavicle','L_Upperarm','L_Forearm','L_Hand')]
    x[:,arm,:3,:3]=smooth(x[:,arm,:3,:3],opt['sigma']);g=fk(x,prior['parents'],z['world_transform']);N=len(x)
    transformed=lambda w,f:((w@inv[f,:3,:3].T+inv[f,:3,3]-h)@A.T)*1000
    cloud=transformed(skin.points(g0)*.001,a);tr=((geom['triangles_m'][geom['mesh_names']=='door_frame_8']-h)@A.T)*1000
    X=np.unique(tr[:,:,0].round(2));Y=np.unique(tr[:,:,1].round(2));Z=np.unique(tr[:,:,2].round(2));x0,x1=X[-2:];y0,y1=Y[-2:];tip=[]
    trial=read(run/opt['grip']/'smooth'/k/'config.json')['refit']['contact_solver'][0];thumb_front=trial['thumb_on_front'];other=trial['opposing_digit'];rec=[];save={}
    for digit,front in [(0,thumb_front),(other,not thumb_front)]:
        ids=skin.tip[digit];pts=cloud[ids];sign=1 if front else -1;Yface=y1 if front else y0;xl=x0-25 if front else x0
        near=np.maximum(np.maximum(xl-pts[:,0],pts[:,0]-x1),0)**2+(pts[:,1]-Yface)**2
        ix=ids[np.argsort(near)[:5]];sample=np.unique(np.r_[ix,skin.digit[digit][::13]])
        n0=np.searchsorted(sample,ix);coeff=skin.coef[sample];goal=cloud[ix];label=('Thumb','Index','Mid','Ring','Pinky')[digit]
        js=[names.index('L_'+label+str(i)) for i in (1,2,3)];start=205;ts=np.arange(start,b);ng=len(ts);orig=x[ts][:,js,:3,:3];bones=skin.bones
        # Only joints from this digit move. Weighted skinning keeps the contact residual in the rendered mesh coordinates.
        def loss(values):
            q=values.reshape(ng,3,3);G=g[ts].astype(np.float64)
            for j,idx in enumerate(js):
                L=x[ts,idx].copy();L[:,:3,:3]=orig[:,j]@so3(q[:,j]);G[:,idx]=G[:,prior['parents'][idx]]@L
            mats=G[:,bones,:3,:].transpose(0,1,3,2).reshape(ng,-1,3)
            pos=coeff@mats
            local=((pos@inv[ts,:3,:3].transpose(0,2,1)+inv[ts,None,:3,3]-h)@A.T)*1000
            pos=local[:,n0];gap=(pos[:,:,1]-Yface)*sign
            support=((pos-goal)*np.array([.5 if front else 1.0,2.5,.13])).reshape(ng,-1)
            barrier=np.minimum.reduce((local[:,:,0]-x0,x1-local[:,:,0],y1-local[:,:,1],local[:,:,1]-y0,-local[:,:,2])).clip(0)
            q=q.reshape(ng,-1)
            diff=lambda z:np.diff(z,axis=0,prepend=z[:1]);vel=diff(q);acc=diff(vel);jerk=diff(acc)
            return np.column_stack([support,3*(.25-gap).clip(0),3*(gap-3.).clip(0),1.8*barrier,.06*q,.6*vel,1.7*acc,1.3*jerk,4*np.maximum(abs(vel)-1.6,0),.8*np.maximum(abs(q)-20,0)]).ravel()
        x0q=np.zeros((ng,9));dim=loss(x0q).size//ng;pat=kron(diags([np.ones(ng-i) for i in range(4)],-np.arange(4)),csr_matrix(np.ones((dim,9))),format='csr')
        sol=least_squares(loss,x0q.ravel(),jac_sparsity=pat,bounds=(-31.,31.),tr_solver='lsmr',tr_options=dict(maxiter=40),max_nfev=80,ftol=2e-5,xtol=2e-5)
        q=sol.x.reshape(ng,3,3);
        for j,idx in enumerate(js):x[ts,idx,:3,:3]=orig[:,j]@so3(q[:,j])
        rec.append(dict(digit=label,face='front' if front else 'return',skin_vertices=ix.tolist(),native_targets_mm=goal.tolist()));save[label]=q
    cfg0=np.load(m['worker'])['local'];write_task(row,src,cfg,z,x,cfg0,[dict(arm_filter_sigma=opt['sigma'],digits=rec,start=start,end=b)],save)
for k in jobs:solve(k)

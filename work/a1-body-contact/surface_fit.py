"""Fit native fingers and bounded scapular glide to the recorded moving surface, above the table."""
from close_digits import *
from qualify_digit_fit import certify
from inspect_pose import table

def fit(k,number):
    src=root/'final'/k
    dst=root/'digit-fits'/str(number)/k
    cfg=read(src/'source-config.json')
    d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);n=len(l)
    m=dict(cfg['views'][cfg['default_view']]['input'],key=k);geom=Geometry(run,m);tbl=table(m)
    receipts=[]
    for ev,me in zip(cfg['interaction_windows'],read(src/'grasp.json')['events']):
        tree,T=surface(geom,ev)
        if tree is None:raise ValueError('requires rigid target')
        b,z=me['begin'],me['end'];s=me['side'];sign=1 if s=='R' else -1
        js=h.idx(s+'_Clavicle')
        knots=np.unique(np.r_[np.arange(b,z,5),z-1]);N=len(knots);rows=np.arange(N)
        inv=T[knots];home=g[knots];data=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'))
        blocks=[]
        for digit,f in enumerate(('Thumb','Index','Mid','Ring','Pinky')):
            jj=[h.idx(f'{s}_{f}{j}') for j in (1,2,3)]
            rest=h.rest[jj,:3,:3];links=l[knots][:,jj]
            init=euler(rest[0].T@l[:,jj[0],:3,:3],'XYZ')
            full=np.stack([init[:,0],init[:,1],sign*init[:,2],sign*euler(rest[1].T@l[:,jj[1],:3,:3],'ZYX')[:,0],sign*euler(rest[2].T@l[:,jj[2],:3,:3],'ZYX')[:,0]],1)
            lo=np.deg2rad([-55,-69,-55,-3,-3] if digit==0 else [-20,-.06,-4,-3,-3])
            hi=np.deg2rad([55,69,82,100,82] if digit==0 else [20,.06,94,100,82])
            def mats_(x):
                return [R.from_euler('XYZ',x[:,:3]*[1,1,sign]).as_matrix(),R.from_euler('z',sign*x[:,3]).as_matrix(),R.from_euler('z',sign*x[:,4]).as_matrix()]
            rel=[]
            for j in jj:
                ids=np.flatnonzero(data['dom']==j);base=skin_points(run,s,home,ids);G=home[:,j]
                rel.append((base-G[:,None,:3,3])@G[:,:3,:3])
            def cloud_(x,jj=jj,rest=rest,links=links,rel=rel):
                pose=home[:,h.parents[jj[0]]].copy();points=[]
                for i,rot in enumerate(mats_(x)):
                    link=links[:,i].copy();link[:,:3,:3]=rest[i]@rot;pose=pose@link
                    points.append(rel[i]@pose[:,:3,:3].transpose(0,2,1)+pose[:,None,:3,3])
                return np.concatenate(points,axis=1)
            blocks.append((jj,rest,full,lo,hi,cloud_,len(rel[0][0])+len(rel[1][0])))
        # Length parameters for the global solve are millimetres.
        shift=np.zeros((N,3));q=[a[2][knots].copy() for a in blocks];prior=[x.copy() for x in q];E=np.eye(5)
        def table_sd(points):
            eq,top=tbl
            u=points[:,:,:2]@eq[:,:2].T+eq[:,2]
            return np.maximum(u.max(2),points[:,:,2]-top)
        minimum=[np.minimum(0,table_sd(a[5](x)).min(1)) if tbl else np.zeros(N) for a,x in zip(blocks,q)]
        # A point on the outside of the mesh and opposing digit contact are solved together.
        for it in range(48):
            jac=[];residual=[]
            for di,(jj,rest,full,lo,hi,cloud_,first) in enumerate(blocks):
                pts=cloud_(q[di])+shift[:,None]*.001
                X=pts@inv[:,:3,:3].transpose(0,2,1)+inv[:,None,:3,3]
                xt=o3.core.Tensor(np.ascontiguousarray(X,'f'));hit=tree.compute_closest_points(xt,nthreads=1)['points'].numpy()
                signed=tree.compute_signed_distance(xt,nthreads=1).numpy();grad=(X-hit)/np.maximum(np.linalg.norm(X-hit,axis=2,keepdims=True),1e-9)
                grad=grad*np.sign(signed)[:,:,None]@inv[:,:3,:3]
                idx1=first+np.abs(signed[:,first:]-.0013).argmin(1);idx2=signed.argmin(1)
                active=di in ev.get('digits',range(5)) and di<3
                ids=[idx1,idx2];values=[(signed[rows,idx1]*1000-1.3) if active else np.zeros(N),np.minimum(0,1000*signed[rows,idx2]+1.5)*3]
                gradients=[grad[rows,idx1]*active,grad[rows,idx2]*(values[1]<0)[:,None]*3]
                if tbl:
                    eq,top=tbl
                    sd=table_sd(pts);ix=sd.argmin(1);ids.append(ix)
                    x=pts[rows,ix];hor=x[:,:2]@eq[:,:2].T+eq[:,2];pl=hor.argmax(1);floor=hor[rows,pl]<x[:,2]-top
                    gn=np.c_[eq[pl,:2],np.zeros(N)];gn[floor]=[0,0,1]
                    err=np.minimum(0,1000*(sd[rows,ix]-minimum[di])-.8)*5
                    values.append(err);gradients.append(gn*(err<0)[:,None]*5)
                idx=np.stack(ids,1);rr=rows[:,None];normal=np.stack(gradients,1)
                J=np.zeros((N,len(ids),28));J[:,:,:3]=normal
                for j,e in enumerate(E):
                    delta=(cloud_(q[di]+e*.00001)+shift[:,None]*.001-pts)[rr,idx]*1e8
                    J[:,:,3+5*di+j]=(normal*delta).sum(2)
                jac.append(J);residual.append(np.stack(values,1))
            J=np.concatenate(jac,1);F=np.concatenate(residual,1)
            x=np.concatenate([shift,*q],1);seed=np.concatenate([shift*0,*prior],1)
            penalty=np.r_[np.full(3,.12),np.full(25,1.)]
            grad=(J.transpose(0,2,1)@F[...,None])[:,:,0]+(x-seed)*penalty
            for di,a in enumerate(blocks):
                sl=slice(3+di*5,8+di*5)
                J[:,:,sl]*=~(((q[di]<=a[3]+1e-5)&(grad[:,sl]>0))|((q[di]>=a[4]-1e-5)&(grad[:,sl]<0)))[:,None]
            jt=J.transpose(0,2,1)
            step=np.linalg.solve(jt@J+np.diag(penalty+1.),-jt@F[...,None]-((x-seed)*penalty)[...,None])[:,:,0]
            shift+=np.clip(step[:,:3],-.85,.85);shift*=np.minimum(1,21/np.maximum(np.linalg.norm(shift,axis=1),1e-9))[:,None]
            for di,a in enumerate(blocks):
                dx=step[:,3+di*5:8+di*5];q[di]=np.clip(q[di]+np.clip(dx,-.045,.045),a[3],a[4])
        ts=np.arange(n);w=np.clip(np.minimum(ts-b+32,z+31-ts)/32,0,1);w=(w*w*(3-2*w))[:,None]
        def extend(arr):return gaussian_filter1d(np.stack([np.interp(ts,knots,v) for v in arr.T],1),3,axis=0)*w
        move=extend(shift)*.001
        l[:,js,:3,3]+=(g[:,h.parents[js],:3,:3].transpose(0,2,1)@move[...,None])[:,:,0]
        for di,(jj,rest,full,lo,hi,cloud_,first) in enumerate(blocks):
            for i,rot in enumerate(mats_(np.clip(full+extend(q[di]-prior[di]),lo,hi))):l[:,jj[i],:3,:3]=rest[i]@rot
        receipts.append(dict(side=s,begin=b,end=z,scapula_peak_mm=float(np.linalg.norm(move,axis=1).max()*1000)))
    for s in 'LR':finger(h,l,s)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    write(dst/'solver.json',dict(read(src/'solver.json'),surface_fit=receipts))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))

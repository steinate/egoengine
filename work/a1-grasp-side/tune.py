"""Search small native wrist and finger corrections using the measured CAD contact normals."""
from refit import *
from scene_contacts import field as voxel
from quality import table_distance
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
def tune(k,n,s,ver,dst):
 m,d0,h,G,e,b,end,tri,T,c,u=frames(k,n,s);f=out/ver/'final'/k;d=dict(np.load(f/'worker.npz'));ids=np.arange(max(0,b-55),min(len(G),end+24));hold=(ids>=b)&(ids<end);ht=tensor(hold);left=ids[0];model=Human();A=ArmSkin(model,s,d['local'],d['world_transform']);jj=A.js;js=jj;N=len(ids);row=torch.arange(N,device=A.body.device);native=A.rotations;old=A.body[ids][:,js,:3,:3];params=A.params()[ids];el=euler(A.rest[2].cpu().numpy().T@d['local'][ids,jj[2],:3,:3],'XYZ');params[:,5]=tensor(el[:,0]);q0=torch.cat([params,tensor(el[:,1:2])],1)
 def raw(q):
    M=native(q[:,:26]);v=torch.zeros_like(q[:,:3]);v[:,1]=q[:,26];o=M.clone();o[:,2]=M[:,2]@rotation(v);return o
 fix=old@raw(q0).transpose(-1,-2);A.rotations=lambda q:fix@raw(q)
 lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
 tt=tensor((T@np.linalg.inv(T[b]))[ids]);xyz=tri@T[b,:3,:3].T+T[b,:3,3];grid,low,high=voxel(xyz,out/(k+'-'+n+'-metric.npz'));geom=(tensor(grid)[None,None],tensor(low),tensor(high),tt)
 # Tabulate nearest surface normals and unsigned distances from the actual CAD.
 lower=xyz.min((0,1))-.014;upper=xyz.max((0,1))+.014;shape=np.ceil((upper-lower)/.0013).astype(int)+1;axes=[np.linspace(z,a,q) for z,a,q in zip(lower,upper,shape)];sc=o3.t.geometry.RaycastingScene(nthreads=2);sc.add_triangles(np.ascontiguousarray(xyz.reshape(-1,3),'f'),np.arange(xyz.size//3,dtype='uint32').reshape(-1,3));mesh=[]
 for xx in np.array_split(axes[0],max(1,len(axes[0])//5)):
    P=np.stack(np.meshgrid(xx,axes[1],axes[2],indexing='ij'),-1).astype('f');res=sc.compute_closest_points(o3.core.Tensor(P),nthreads=2);cp=res['points'].numpy();nr=res['primitive_normals'].numpy();nr[((cp-c)*nr).sum(-1)<0]*=-1;mesh.append(np.concatenate([cp,nr],-1))
 lookup=tensor(np.concatenate(mesh).reshape(-1,6));lower=tensor(lower);isc=tensor((shape-1)/(upper-lower.cpu().numpy()));mx=torch.as_tensor(shape-1,device=row.device);fit=read(Path(m['layout'])/'fit.json');groups=[np.flatnonzero(np.isin(A.dom,jj[4+j*3:7+j*3])) for j in range(5)]
 # Normal opposition is measured directly on the closest triangles. Keep three
 # different native skin witnesses on each of the two contact patches.
 angles=np.array([[x,y,z] for x in [-1,0,1] for y in [-1,0,1] for z in [-1,0,1] if (x,y,z)!=(0,0,0)],float);angles/=np.linalg.norm(angles,axis=1,keepdims=True);angles=tensor(angles);strict=dst!='tuned';ctr=tensor(c);refdir=tensor(u);pre=tensor((ids>=b-15)&(ids<=b+3));mids=[A.ids[h.idx(s+'_'+j+'1')] for j in ['Index','Mid','Ring','Pinky']];w=A.ids[jj[3]]
 scale=np.array([.7,.8,.8,.8,.8,1.1,2.,2.,2.3,4.2,5.,5.,4.,5.,3.,4.,4.,3.,4.,4.,3.,4.,4.,3.,4.,4.,2.0])*D;scale=tensor(scale)
 def evalq(delta):
    q=(q0+delta).clamp(lo,hi);p,g=A.vertices(ids,q);sd=sdf(p,geom);tab=table_distance(p,fit);loc=(p-tt[:,None,:3,3])@tt[:,:3,:3];ix=torch.minimum(torch.round((loc-lower)*isc).long().clamp_min(0),mx);vals=lookup[(ix[:,:,0]*shape[1]+ix[:,:,1])*shape[2]+ix[:,:,2]];gap=(loc-vals[:,:,:3]).norm(dim=2)*1000
    multi=[];allothers=[]
    for j,gr in enumerate(groups):
       cp=vals[:,gr,:3];nr=vals[:,gr,3:];sg=1 if j==0 else -1
       affinity=(nr@angles.T)*sg;proj=((cp-ctr)@angles.T)*sg*1000
       z=gap[:,gr,None]+relu((.83 if strict else .74)-affinity)*18+relu(1.9-proj)*.7
       # If a skin vertex is inside the solid it cannot support the external grasp.
       z=z+relu(-1.8-sd[:,gr,None]*1000)*3
       val=z.topk(8 if strict else 4,1,largest=False).values.mean(1)
       if j==0:multi=val
       else:allothers.append(val)
    acc=torch.maximum(multi,torch.stack(allothers,0).amin(0)).amin(1)
    pen=relu(-sd.amin(1)*1000-(1.7 if strict else 2.3));floor=relu(-tab.amin(1)*1000+.3);palm=.45*g[:,w,:3,3]+.55*g[:,mids,:3,3].mean(1);ss=relu(16.-((palm-ctr)*refdir).sum(1)*1000)
    distcols=np.flatnonzero(np.isin(A.dom,[jj[6+3*i] for i in e.get('digits',range(5))]))
    distal=gap[:,distcols].amin(1)
    distloss=relu(distal-2.15).square()*ht*5 if dst.startswith('tips') else 0
    return (distloss+relu(acc-(.4 if strict else 1.0)).square()*ht+pen.square()*8+floor.square()*8+ss.square()*pre*.5),q
 witness=np.load(f/'native-contacts-after.npz') if strict else None
 mask=np.ones(N)
 if strict:
    defect=(~witness['patch_opposed'])|(witness['depth'][-(end-b):]>2.9)
    mask=np.zeros(N);mask[hold]=defect
    if dst.startswith('tips'):mask[hold]=1
    pp,_=A.vertices(ids);mask=np.maximum(mask,(table_distance(pp,fit).amin(1).cpu().numpy()<-.0004))
    mask=gaussian_filter1d(maximum_filter1d(mask,7),1.35,mode='nearest')
 rng=np.random.default_rng(11+sum(map(ord,dst)));delta=torch.zeros_like(q0);cost,_=evalq(delta);std=1.;z=1;sm=delta
 for it in range(1050):
    if it in (420,700,890):std*=.62
    if it%18==0:sm=tensor(gaussian_filter1d(delta.cpu().numpy(),2.1,axis=0,mode='nearest'))
    noise=tensor(rng.normal(size=(1,27)))*scale*std;test=delta+noise
    if it%4==0:test=sm+noise
    if it%15==0:test=sm.clone()
    if it%9==0:test=delta+.48*(sm-delta)+noise*.25
    if it%13==0:test=delta+torch.roll(delta,1 if it%2 else -1,0)-delta+noise*.16
    test=test.clamp(-.51,.51);test[:,:7]=test[:,:7].clamp(-.14,.14)
    new,x=evalq(test);test=x-q0
    def reg(v):return .4*(v/scale).square().mean(1)+1.1*((v-sm)/scale).square().mean(1)
    ok=(new+reg(test))<(cost+reg(delta));delta=torch.where(ok[:,None],test,delta);cost=torch.where(ok,new,cost)
    if it%200==0:print(it,'error95',round(float(cost[hold].quantile(.95)),1),flush=True)
 # C1 temporal regularization in local joint coordinates.
 delta=tensor(gaussian_filter1d(delta.cpu().numpy(),1.15,axis=0,mode='nearest'));wgt=mask*smooth((ids-ids[0])/10)*smooth((ids[-1]-ids)/10);q=(q0+delta*tensor(wgt)[:,None]).clamp(lo,hi);l=d['local'];l[np.ix_(ids,js)]=l[np.ix_(ids,js)].copy();rr=A.rotations(q).cpu().numpy()
 for j,a in enumerate(js):l[ids,a,:3,:3]=rr[:,j]
 t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];sc,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(sc) if (z>h.cap[i]+.03).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,bad);target=out/dst/'final'/k;target.mkdir(exist_ok=True,parents=True);np.savez_compressed(target/'worker.npz',**d);write(target/'source.json',read(f/'source.json'))
if __name__=='__main__':
 with torch.no_grad():tune(*sys.argv[2:7])

"""Optimize signed skin clearance while retaining opposed contact patches and testing physical lift."""
from cube_screen import *
from cube_temporal import shutil
def run(k,s,source,weight):
 c=Stack(k,s);base=c.out;src=base/source;o=base/'clear'/(s+str(weight));o.mkdir(parents=True,exist_ok=True);c.out=o
 for suf in ['grip.npz','open.npz']:shutil.copy(src/(s+'-'+suf),o)
 x=np.load(src/'worker.npz')['local'].copy();gr=np.load(o/(s+'-grip.npz'));W=c.z['world_transform'];g=fk(x,parents,W);frames=np.arange(len(x));ii=np.arange(c.a,c.b);v=whole_skin(g[ii],c.sk);O=c.O[ii];V=(v-O[:,None,:3,3])@O[:,:3,:3]*1000
 def field(P):return c.sd(P.reshape(-1,3)).reshape(P.shape[:-1])
 # Differentiate only near the native surface, including proximal phalanges and palm.
 idx=np.flatnonzero(field(V).min(0)<6);V=V[:,idx];dom=c.sk.bones[c.sk.coeff[:,:,3].argmax(1)][idx];thumb=np.isin(dom,c.ids[0]);normal=gr['normals'][0];I=np.eye(3);cols=np.repeat(I[None,None],len(idx),axis=1)[0];K=np.concatenate([cols,np.broadcast_to(thumb[:,None]*normal,(len(idx),3))[:,None]],axis=1)
 K=np.broadcast_to(K,(len(ii),*K.shape));K=np.concatenate([K,np.cross(I[None,None,:,:],V[:,:,None,:])*.03],axis=2)
 params=np.zeros((len(ii),7));pads=[np.where(np.isin(idx,q))[0] for q in [*c.pads[:3],c.palm]];original=field(V)
 for _ in range(9):
    P=V+np.einsum('nk,nvkc->nvc',params,K);dist=field(P);grad=np.stack([(field(P+ax*.25)-field(P-ax*.25))/.5 for ax in I],2)
    J=np.einsum('nvc,nvkc->nvk',grad,K);order=np.argsort(dist,axis=1)[:,:18];rows=np.arange(len(ii))[:,None]
    D=dist[rows,order];A=J[rows,order];err=np.minimum(0,D+1.65);A=A*(err<0)[:,:,None]
    priority=1+10*(D< -3.5)
    A*=priority[:,:,None];err*=priority
    for i,pad in enumerate(pads):
        if not len(pad):continue
        ids=pad[np.argsort(abs(original[:,pad]),axis=1)[:,:5]]
        close=np.abs(original[rows,ids])<2.5;ov=dist[rows,ids];w=.65 if i!=3 else .46
        A=np.concatenate([A,J[rows,ids]*close[:,:,None]*w],1);err=np.c_[err,((ov-.1)*close)*w]
    dp=np.linalg.solve(tr(A)@A+1.8*np.eye(7),-tr(A)@err[:,:,None]-params[:,:,None]*.16)[:,:,0];params=np.clip(params+dp*.72,[-9,-9,-9,-1,-4,-4,-4],[9,9,9,7,4,4,4]);params=smooth(params,1.,axis=0,mode='nearest')
 par=params[np.clip(frames-c.a,0,len(ii)-1)]*float(weight);blend=ease((frames-c.a+19)/17)*ease((c.b+20-frames)/20);par*=blend[:,None];F=c.O[np.clip(frames,0,c.b-1),:3,:3];diff=mv(F,par[:,:3])*.001;cl=parents[jids(s)[0]];x[:,cl,:3,3]+=mv(tr(g[:,parents[cl],:3,:3]),diff)
 Q=F@mats(par[:,4:]*.03)@tr(F);j=jids(s)[0];P=g[:,parents[j],:3,:3];x[:,j,:3,:3]=tr(P)@Q@P@x[:,j,:3,:3]
 pivot=c.O[np.clip(frames,0,c.b-1),:3,3];x[:,cl,:3,3]+=mv(tr(g[:,parents[cl],:3,:3]),mv(Q-np.eye(3),g[:,j,:3,3]-pivot))
 # A native thumb MCP rotation creates separation; bone lengths remain unchanged.
 j=c.ids[0,0];tip=whole_skin(g,c.sk)[:,c.pads[0]].mean(1);lever=tip-g[:,j,:3,3];direction=mv(F,normal)
 spin=np.cross(lever,direction)*(par[:,3]*.001/(np.sum(lever**2,axis=1)+1e-9))[:,None];P=g[:,parents[j],:3,:3];x[:,j,:3,:3]=tr(P)@mats(spin)@P@x[:,j,:3,:3]
 g=fk(x,parents,W);q,bad=limits(x,g,s);depth=-c.field.query(whole_skin(g[ii],c.sk),ii).min(1)*1000
 m=dict(input=source,weight=float(weight),bad=int(bad.sum()),cross=int(hits_all(g,c.sk).sum()),elbow=q['肘横移'],motion=motion(g,x)[s],depth=float(depth.max()),p95=float(np.percentile(depth,95)),trials=[])
 for force in [0,1.5,3.,4.8]:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'metrics.json').write_text(json.dumps(m));print(s,weight,m['bad'],m['cross'],m['depth'],m['p95'],r['passed'],r['max_carry_rotation_deg'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

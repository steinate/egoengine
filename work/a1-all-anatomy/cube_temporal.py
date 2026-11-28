"""Optimize the entire carry with a stationary wrist contact frame and bounded native joints."""
from cube_screen import *
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares
import shutil
def stabilize(c,x,sigma):
 W=c.z['world_transform'];s=c.s;u,e,w=jids(s);cl=parents[u]
 g=fk(x,parents,W);f=np.arange(len(x));weight=ease((f-c.a+50)/26)*ease((c.b+48-f)/26)
 ii=np.flatnonzero(weight>0);n=len(ii);go=g[ii];ww=weight[ii]
 hand=go[:,w,:3,:3];wpos=go[:,w,:3,3];sw=smooth(wpos,sigma,axis=0,mode='nearest');wpos=wpos+(sw-wpos)*ww[:,None]
 # Fit the shoulder and elbow around a fixed hand orientation with the native arm lengths.
 B=tr(rest[e,:3,:3])@x[ii,e,:3,:3];rollaxis=unit(rest[w,:3,3]);el0=x[ii,e,:3,:3];wr0=x[ii,w,:3,:3]
 guess=np.tile([81.,0,0,0],(n,1))
 def parts(y):
    bend,roll,flex,dev=np.deg2rad(y.reshape(n,4).T)
    el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(rollaxis,roll)
    wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
    U=hand@tr(wr)@tr(el);E=wpos-mv(U@el,rest[w,:3,3]);Sh=E-mv(U,rest[e,:3,3]);return U,el,wr,E,Sh
 def recover(y):
    U,el,wr,E,S=parts(y);return np.c_[matrot(tr(el0)@el),matrot(tr(wr0)@wr)]
 for _ in range(9):
    b=recover(guess);J=np.stack([(recover(guess+d*.05)-b)/.05 for d in np.eye(4)],2)
    guess+=np.linalg.solve(tr(J)@J+.00000001*np.eye(4),-tr(J)@b[:,:,None])[:,:,0].clip(-22,22)
 lo=[30.4,-49.6,-29.9,-14.8];hi=[129.4,49.6,29.9,14.8];guess=np.clip(guess,lo,hi)
 S0=go[:,u,:3,3];Sm=smooth(S0,15,axis=0,mode='nearest');Em=smooth(go[:,e,:3,3],7,axis=0,mode='nearest');Sref=(1-ww[:,None])*S0+ww[:,None]*(.4*S0+.6*Sm)
 def fn(y):
    p=y.reshape(n,4);U,el,wr,E,S=parts(p)
    if os.getenv('HOI_ELBOW_TORSO_FRAME')=='1':
     delta=S-go[:,u,:3,3];body=smooth(delta,3.,axis=0,mode='nearest')
     other=go[:,jids('R' if s=='L' else 'L')[0],:3,3]+body
     axis=unit((S-other)*(1 if s=='R' else -1))
     rel=((E-go[:,names.index('Spine02'),:3,3]-body)*axis).sum(1)
    else:rel=(E-S)[:,0]
    delta=np.diff(rel,prepend=rel[0]);dd=np.diff(p,axis=0,prepend=p[:1]);cap=np.sign(delta)*np.maximum(abs(delta)-float(os.getenv('CUBE_ELBOW_CAP','.0052')),0)
    return np.c_[(S-Sref)*10,(E-Em)*4,(p-guess)*.0015,dd*.014,cap*360].ravel()
 block=15;J=lil_matrix((n*block,n*4),dtype=int)
 band=12 if os.getenv('HOI_ELBOW_TORSO_FRAME')=='1' else 1
 for i in range(n):J[i*block:(i+1)*block,max(i-band,0)*4:min(n,i+band+1)*4]=1
 res=least_squares(fn,guess.ravel(),bounds=(np.tile(lo,n),np.tile(hi,n)),jac_sparsity=J.tocsr(),max_nfev=35,ftol=2e-5)
 U,el,wr,E,S=parts(res.x);x=x.copy();w0=g[:,w,:3,3].copy()
 for j,M in [(u,tr(go[:,cl,:3,:3])@U),(e,el),(w,wr)]:
    x[ii,j,:3,:3]=qslerp(x[ii,j,:3,:3],M,ww[:,None])
 g1=fk(x,parents,W);diff=np.zeros_like(w0);diff[ii]=(wpos-g1[ii,w,:3,3])*ww[:,None];dr=smooth(diff,3,axis=0,mode='nearest')
 x[:,0,:3,3]+=dr@W[:3,:3];x[:,cl,:3,3]+=mv(tr(g[:,parents[cl],:3,:3]),diff-dr)
 return x
def run(k,s,choice,sigma):
 c=Stack(k,s);base=c.out;src=base/choice;o=base/'smooth'/(s+str(sigma));o.mkdir(parents=True,exist_ok=True);c.out=o
 for suf in ['grip.npz','open.npz']:shutil.copy2(src/(s+'-'+suf),o)
 x0=np.load(src/'worker.npz')['local'];x=stabilize(c,x0,float(sigma));g=fk(x,parents,c.z['world_transform']);q,bad=limits(x,g,s)
 m=dict(input=choice,sigma=float(sigma),elbow_cap_m=float(os.getenv('CUBE_ELBOW_CAP','.0052')),bad=int(bad.sum()),cross=int(hits_all(g,c.sk).sum()),elbow=q['肘横移'],rate=max(peakrot(x[:,j,:3,:3]) for j in jids(s)),motion=motion(g,x)[s],trials=[])
 forces=[0.,1.,2.5,4.]
 if (src/'choice.json').exists():forces.insert(0,read(src/'choice.json')['contacts']['preload_N'])
 for force in forces:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 print(k,s,sigma,m['elbow'],m['motion'],r['passed'],r['max_carry_rotation_deg'],flush=True)
 (o/'metrics.json').write_text(json.dumps(m));np.savez_compressed(o/'worker.npz',**dict(c.z,local=x))
if __name__=='__main__':run(*sys.argv[1:])

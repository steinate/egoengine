from side_reach import *
from contextlib import redirect_stdout
import io,shutil
def go(k,name,s):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,name,s);r=out/'library'/k;r.mkdir(parents=True,exist_ok=True);screen=read(out/'screen.json');opts=[];allposes=[]
 for key,rows in screen.items():
    if not any(z in key for z in ['single_pick','sort_the_rubbish','teabox','glues','tooth','priced','pack_in','stack_the_boxes','flower','recovery_pick','colorful_cups','redwine','brushes']):continue
    srcw=out/'alternate/final'/key/'worker.npz' if key=='pour_redwine_right_arm' else src/'final'/key/'worker.npz';ww=np.load(srcw);l=ww['local'];G=h.fk(l,ww['world_transform']);w,p=pose(h,G,s);f=skin_points(run,s,G)
    for ev in rows:
       if ev['side']!=s or ev['end']-ev['begin']<30:continue
       f0=ev['begin']+17;z=f[f0];W=G[f0,h.idx(s+'_Hand')];span=np.linalg.norm(z[0]-z[1:],axis=1);digit=1+np.argmin(abs(span-.041));cen=(z[digit]+z[0])/2;offset=W[:3,3]-cen;allposes.append((W.copy(),cen,l[f0,:,:3,:3].copy(),span[digit-1],key,offset))
 i=0
 for W,cen,hand,span,key,offset in allposes:
    if np.linalg.norm(offset)>.22:continue
    # Rotate a native grasp into a near-side approach. The wrist stays behind
    # the palm toward the actor as well as to the side of the object.
    forward=np.cross([0,0,1],u*(1 if s=='R' else -1))
    for fac in (.32,.80):
       direct=u*fac-forward*(1-fac);yaw=np.arctan2(direct[1],direct[0])-np.arctan2(offset[1],offset[0]);yaw=(yaw+np.pi)%(2*np.pi)-np.pi
       Q=Rotation.from_euler('z',yaw).as_matrix();want=W.copy();want[:3,:3]=Q@W[:3,:3];want[:3,3]=c+Q@offset;i+=1;np.savez(r/(str(i)+'.npz'),wrist=want,fingers=hand)
       # Sort the small library first by a direct positional and orientation
       # comparison, then run bounded arm FK at several points in the actual episode.
       er=np.linalg.norm(want[:3,3]-g[b,h.idx(s+'_Hand'),:3,3])+.095*Rotation.from_matrix(want[:3,:3].T@g[b,h.idx(s+'_Hand'),:3,:3]).magnitude()+abs(span-.042)*.5
       opts.append((er,i,key))
 outscore=[]
 for _,i,key in sorted(opts)[:18]:
    a='proto:'+str(i)
    with redirect_stdout(io.StringIO()):solve(k,name,s,a,28)
    z=np.load(out/('reach'+a)/'final'/k/'reach.npz');sel=(z['i']>=b)&(z['i']<end);err=np.linalg.norm(z['err'][sel],axis=1)*1000;score=err.mean()+.3*err.max();outscore.append((score,a,key));print(a,key,round(score,2),flush=True)
 score,a,key=min(outscore);print('best native seed',score,a,key,flush=True);solve(k,name,s,a,1);dr=out/('reach'+a)/'final'/k;dst=out/'native'/'final'/k;dst.mkdir(parents=True,exist_ok=True)
 for f in ('worker.npz','source.json'):shutil.copy2(dr/f,dst/f)
if __name__=='__main__':
 with threadpool_limits(1):go(*sys.argv[2:5])

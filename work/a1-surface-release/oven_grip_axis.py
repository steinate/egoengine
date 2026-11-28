"""Pivot around the opposed pad contact line and the food axis; retain the registered grip and clear the jacket cuff."""
from fit_surface import *
import time
from pxr import UsdSkel
seed=(root/'oven_swivel.py').read_text().split('window=np.clip')[0];exec(seed)
cfg=read(src.with_name('config.json'));ev=next(e for e in cfg['interaction_windows'] if e.get('link')=='food');GR=Geometry(run,dict(m,key=k));food,it=surface(GR,ev);T=np.linalg.inv(it)
skin=Skin(run/'a1-slender-grip/skin-R.npz',prior,'R');ff=np.load(run/'a1-slender-grip/skin-R.npz')['tri'];edges=np.unique(np.sort(np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]),axis=1),axis=0)
f=220;pp=skin.points(g[f])*.001@it[f,:3,:3].T+it[f,:3,3];du=food.compute_distance(tensor(pp),nthreads=1).numpy();pad=sorted(range(1,5),key=lambda j:du[skin.tip[j]].min())[0];pair=np.stack([pp[ids[np.argmin(du[ids])]] for ids in [skin.tip[0],skin.tip[pad]]]);C=pair.mean(0);opposition=unit(pair[1]-pair[0]);stage=Usd.Stage.Open(m['stage']);obj=stage.GetPrimAtPath('/World/Food/Aligned');M=it[f]@np.asarray(UsdGeom.Xformable(obj).ComputeLocalToWorldTransform(f)).T;p=triangles(obj).reshape(-1,3)@M[:3,:3].T+M[:3,3];axisfood=np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0];median=p.mean(0);centeraxis=median+axisfood*((C-median)@axisfood)
rollweight=np.clip((t-176)/34,0,1)*np.clip((304-t)/35,0,1);rollweight=rollweight**2*(3-2*rollweight)
def apply(fr,localaxis,center,angle,swivel):
    ww=rollweight[fr];B=Rotation.from_rotvec((T[fr,:3,:3]@localaxis)*np.deg2rad(ww*angle)[:,None]).as_matrix();cc=(T[fr,:3,:3]@center)+T[fr,:3,3];wp=g[fr,wrist,:3,3];tar=(B@(wp-cc)[:,:,None])[...,0]+cc;Y=x[fr].copy();reach(Y,g[fr],'R',tar-wp,B@g[fr,wrist,:3,:3]);GG=fk(Y,prior['parents'],data['world_transform']);Q=Rotation.from_rotvec(unit(GG[:,wrist,:3,3]-GG[:,shoulder,:3,3])*np.deg2rad(ww*swivel)[:,None]).as_matrix();U=Q@GG[:,shoulder,:3,:3];F=Q@GG[:,elbow,:3,:3];Y[:,shoulder,:3,:3]=GG[:,parent,:3,:3].transpose(0,2,1)@U;Y[:,elbow,:3,:3]=U.transpose(0,2,1)@F;Y[:,wrist,:3,:3]=F.transpose(0,2,1)@GG[:,wrist,:3,:3];return Y
def assess(fr,Y):
   sleeve=hits(Y,fr);cost=750*(sleeve>=4).sum()+sleeve.sum()*1.3;G=fk(Y,prior['parents'],data['world_transform']);records=[]
   for i,f in enumerate(fr):
      wp=skin.points(G[i])*.001;P=wp@it[f,:3,:3].T+it[f,:3,3];S=wp@H[f,:3,:3].T+H[f,:3,3];ds=food.compute_distance(tensor(P),nthreads=1).numpy();near=sc.compute_distance(tensor(S),nthreads=1).numpy();th=raycross(food,P,edges[ds[edges].min(1)<.022]) if ds.min()<.01 else 0;hh=raycross(sc,S,edges[near[edges].min(1)<.02]) if near.min()<.013 else 0
      gap=0
      if 140<=f<262:
        gap=max(0,ds.min()*1000-2)**2+max(0,sorted(ds[ix].min()*1000 for ix in skin.tip)[1]-6)**2
      cost+=650*((th>=3)+(hh>=4))+th+hh+8*gap;records.append([int(sleeve[i]),int(th),int(hh)])
   return float(cost),np.array(records)
options=[]
fr=np.array([205,216,224,231,237,244,254,266,277])
for label,ax,origin in [('opposed',opposition,C),('long',axisfood,centeraxis),('across',unit(np.cross(opposition,axisfood)),C)]:
 for ang in [-65,-45,-30,-17,-8,0,8,17,30,45,65]:
  for pole in [-20,0,20,40]:
   if ang==0 and label!='long':continue
   Y=apply(fr,ax,origin,ang,pole);cost,met=assess(fr,Y);score=cost+.025*abs(pole)+.02*abs(ang)
   options.append((score,label,ax,origin,ang,pole))
whole=np.arange(175,306);rank=sorted(options,key=lambda q:q[0]);best=None
for _,label,ax,c,ang,pole in rank[:12]:
 Y=apply(whole,ax,c,ang,pole);cost,met=assess(whole,Y);score=cost+.05*abs(pole)+.03*abs(ang)
 if best is None or score<best[0]:best=(score,label,ang,pole,Y,met)
 if score<12:break
cost,lab,ang,pol,Y,met=best;res=x.copy();res[whole]=Y;rec={'axis':lab,'pivot_degrees':ang,'elbow_swivel_degrees':pol,'sampled_cost':float(cost),'cuff':runs(met[:,0]>=4,whole,4),'food':runs(met[:,1]>=3,whole,3),'housing':runs(met[:,2]>=4,whole,4)}
write_task(r,src,cfg,data,res,np.load(m['worker'])['local'],[rec],{'weight':rollweight});print(rec,flush=True)

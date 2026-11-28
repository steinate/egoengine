"""Give the loaded forearm clearance from the jacket without moving the wrist or fingers."""
from kettle_motion import *
from torso_fit import backs,cloud,clearance
def solve(c,x):
    W=c.z['world_transform'];g=fk(x,parents,W);s=c.s;u,h,w=jids(s);sp=names.index('Spine02');root=int(np.flatnonzero(parents<0)[0])
    surface=cloud(g,s,8);t=np.arange(len(x))
    # Spread the stance change over one second on either side of an envelope warning.
    risk=np.clip((.024-clearance(surface,g[:,sp]))/.022,0,1);weight=smooth(maximum_filter1d(risk,61),17,mode='nearest')
    sampled=np.arange(0,len(x),6);G=g[sampled];xx=x[sampled];r=weight[sampled];skin=surface[sampled];spin=G[:,sp].copy()
    def posture(G,xx,v,dr,db,yaw):
        elbow,U,shift=backs(G,xx,s,v*dr,v*db);Q=axisrot([0,0,1.],np.deg2rad(yaw)*v)
        S=G[:,u,:3,3];Ulocal=tr(Q@G[:,parents[u],:3,:3])@U
        P=G[:,sp].copy();P[:,:3,3]=S+shift+mv(Q,P[:,:3,3]-S);P[:,:3,:3]=Q@P[:,:3,:3]
        rootpos=S+shift+mv(Q,G[:,root,:3,3]-S)
        return P,elbow,Ulocal,rootpos,Q
    scored=[]
    for dr in (-34,-18,0,18,34):
        for db in (-32,-15,0,15,32):
            for yaw in (-14,-7,0,7,14):
                P,*_=posture(G,xx,r,dr,db,yaw);dd=np.maximum(0,.002-clearance(skin,P))*1000
                cost=dd.max()+dd.mean()*.6+.017*(abs(db)+abs(dr))+.055*abs(yaw)
                scored.append((cost,dr,db,yaw))
    best=(float('inf'),None,None)
    for _,dr,db,yaw in sorted(scored)[:26]:
        for factor in (1.,.78,.60):
            P,el,U,rp,Q=posture(g,x,weight,factor*dr,factor*db,factor*yaw)
            y=x.copy();y[:,root,:3,3]+=(rp-g[:,root,:3,3])@W[:3,:3]
            y[:,root,:3,:3]=W[:3,:3].T@Q@W[:3,:3]@x[:,root,:3,:3]
            y[:,h,:3,:3]=el;y[:,u,:3,:3]=U;gg=fk(y,parents,W);m=motion(gg,y);valid=True
            for ss in 'LR':
                lm,bad=limits(y,gg,ss)
                if bad.any() or lm['肘横移']['max']>8 or max(peakrot(y[:,j,:3,:3]) for j in jids(ss))>6 or m[ss]['wrist_speed_peak_mm_frame']>42 or m[ss]['wrist_accel_peak_mm_frame2']>14:valid=False;break
            if not valid:continue
            dif=np.max(abs(gg[:,w]-g[:,w]));assert dif<1e-5,dif
            dep=max(0,-clearance(surface,P).min())*1000
            if dep<best[0]:best=(dep,y,[float(dr*factor),float(db*factor),float(yaw*factor)])
            if dep<1:break
        if best[0]<1:break
    if best[1] is None:return x
    print('jacket',c.s,best[0],best[2],flush=True)
    (c.out/'stance.json').write_text(json.dumps({'roll_bend_yaw_deg':best[2],'sampled_envelope_depth_mm':best[0]}))
    return best[1]

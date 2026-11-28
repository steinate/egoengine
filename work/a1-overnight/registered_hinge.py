"""Evaluate the recorded hand against a passive hinge, in the registered mechanism frame."""
from qualification import HERE
from door_outward import *
from scipy.interpolate import RegularGridInterpolator
from frame_visibility import examine

def simulate(pads,axis,surface,mass,loaded):
    angle=speed=0.; out=[angle];dt=1/30/16;I=mass*WID**2/3
    for f in range(1,len(pads)):
        for step in range(1,17):
            pt=pads[f-1]+(pads[f]-pads[f-1])*step/16
            c,s=np.cos(angle),np.sin(angle)
            dx=pt[:,:,0]-axis[0];dy=pt[:,:,1]-axis[1]
            x=axis[0]+c*dx+s*dy;y=axis[1]-s*dx+c*dy
            face=surface(np.stack((x,pt[:,:,2]),-1))
            depth=y-face
            # Unilateral backside contact only; only digits which approached from the cavity qualify.
            ok=np.isfinite(face)&(depth>0)&(depth<.012)
            F=np.clip(np.max(np.where(ok,depth,0),axis=1)*1000,0,5)
            lever=np.max(np.where(ok,x-axis[0],0),axis=1)
            tau=float(F@lever) if loaded else 0.
            speed+=(tau-.026*speed)*dt/I
            speed=np.sign(speed)*max(0,abs(speed)-.012*dt/I)
            angle+=speed*dt
        out.append(angle)
    return np.asarray(out)
def run_check():
    d=folder/'overnight_registered'/KEY;z=np.load(d/'worker.npz');gs=fk(z['local'],prior['parents'],z['world_transform'])
    # Relative rotation is measured after removing the housing pose for each frame.
    static=np.linalg.inv(T[0])@to_shell;rel=static@T
    truth=np.unwrap(np.arctan2(rel[:,1,0],rel[:,0,0]));A=np.eye(2)-rel[:,:2,:2]
    axis=np.linalg.lstsq(A.reshape(-1,2),rel[:,:2,3].ravel(),rcond=None)[0]
    xx=np.linspace(0,WID,161);zz=np.linspace(0,H,141);grid=np.stack(np.meshgrid(xx,zz,indexing='ij'),-1)
    flat=grid.reshape(-1,2);rays=np.zeros((len(flat),6));rays[:,[0,2]]=flat;rays[:,1]=-.08;rays[:,4]=1
    heights=door.cast_rays(tensor(rays),nthreads=1)['t_hit'].numpy()-.08;heights[~np.isfinite(heights)]=np.nan
    surface=RegularGridInterpolator((xx,zz),heights.reshape(grid.shape[:2]),bounds_error=False,fill_value=np.nan)
    mesh=np.load(run/'a1-slender-grip/skin-R.npz')['tri'];edges=np.unique(np.sort(mesh[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    pads=[];sh=[];ct=[];dp=[];visible=examine((KEY,'overnight_registered'))[1]
    for f,M in enumerate(gs):
        p=skin.points(M)*.001;ps=transform(to_shell[f],p);sdf=signed(shell,ps)
        crosses=raycross(shell,ps,edges)
        sh.append([crosses,round(max(0,float(-sdf.min())*1000),2)])
        loc=transform(np.linalg.inv(T[f]),p);dp.append(max(0,float(-signed(door,loc).min())*1000))
        hands=[];counts=[]
        for ids in skin.tip[1:3]:
            v=loc[ids];q=door.compute_closest_points(tensor(v),nthreads=1);delta=v-q['points'].numpy();norm=q['primitive_normals'].numpy()
            facing=np.where((delta*norm).sum(1)>=0,1,-1)*norm[:,1]
            ok=(facing<-.65)&(delta[:,1]<.0002)&(np.linalg.norm(delta,axis=1)<.0035)
            counts.append(int(ok.sum()>=3 and np.ptp(q['points'].numpy()[ok],axis=0).max()>.0015))
            hand=transform(static[f],p[ids]);hands.append(np.pad(hand,((0,max(map(len,skin.tip[1:3]))-len(hand)),(0,0)),mode='edge'))
        pads.append(hands);ct.append(counts)
    res={};pads=np.array(pads)
    for mass,load in [(.25,True),(.35,True),(.50,True),(.35,False)]:
        result=simulate(pads,axis,surface,mass,load)
        res[f'{mass}kg-hand{int(load)}']=dict(final_delta_deg=round(np.rad2deg(result[-1]),2),rmse_deg=round(np.rad2deg(np.mean((truth-result)**2)**.5),2))
    rep=dict(worker_sha256=sha(d/'worker.npz'),reference_delta_deg=round(float(np.rad2deg(truth[-1])),2),axis_local_m=axis.tolist(),passive_hinge=res,two_inner_pads_in_189=int(np.all(ct,axis=1)[88:].sum()),depth_max_mm=round(max(dp),2),shell_edge_crossing=spans(np.array(sh)[:,0]>0),shell_deep_confirmed=spans((np.array(sh)[:,0]>=3)&(np.array(sh)[:,1]>=4)),visible=visible,model='one rotational DOF, inner surface from CAD rays, two prescribed fingertip pads, normal-only springs 1000 N/m, max 5 N/digit, hinge Coulomb friction 0.012 Nm and viscosity 0.026 Nms/rad; no commanded angle, no latch')
    dest=HERE/'mechanics/overnight_registered'/(KEY+'.json');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(rep));print(json.dumps(rep),flush=True)
if __name__=='__main__':run_check()

"""Independent free-body lift with compliant pads bound to the rendered native skin patches."""
from cube_load import *
import xml.etree.ElementTree as ET
import mujoco as mj
from scipy.spatial.transform import Rotation
def measure(c,x,force,enabled=True,record=False):
    start=max(0,c.a-36);stop=c.b;T=c.O[start:stop];G=fk(x[start:stop],parents,c.z['world_transform']);sk=c.sk;pts=whole_skin(G,sk)
    cfg=np.load(c.out/(c.s+'-grip.npz'));hold=c.a+4-start;v,_,_=c.shape(cfg['parameters']);v=v@cfg['M'][:3,:3].T+cfg['M'][:3,3]*1000
    mass=read(old_archive/'asset_mass'/(c.key+'.json'))['values'][c.ev['object']]['bodies'][0]['mass_kg'];xml=ET.Element('mujoco');E=ET.SubElement;vec=physics.vec
    E(xml,'compiler',inertiafromgeom='false');E(xml,'option',gravity='0 0 -9.81',timestep=str(1/720),integrator='implicitfast',cone='elliptic',iterations='65')
    E(E(xml,'default'),'geom',friction='.65 .001 .0001',condim='3',solref='.008 1',solimp='.91 .98 .001')
    asset=E(xml,'asset');world=E(xml,'worldbody');O=E(world,'body',name='cube',pos=vec(T[0,:3,3]),quat=vec(physics.quat(T[0,:3,:3])))
    E(O,'freejoint');span=np.ptp(c.obj,axis=0);E(O,'inertial',pos=vec(c.obj.mean(0)*0),mass=str(mass),diaginertia=vec(mass/12*((span**2).sum()-span**2)))
    E(asset,'mesh',name='cad',vertex=vec(c.obj[ConvexHull(c.obj).vertices]));E(O,'geom',type='mesh',mesh='cad',contype='1',conaffinity='6')
    table=(c.obj@T[0,:3,:3].T+T[0,:3,3])[:,2].min();E(world,'geom',type='plane',size='3 3 .02',pos=vec([0,0,table]),contype='4',conaffinity='3')
    trajectories=[];loads=[];labels=[];ns=[];grp_index=[];jj=0
    for i,gp in enumerate([*c.pads,c.palm]):
        norm=cfg['normals'][i];sd=c.sd(v[gp]);near=(abs(sd)<3.6)&(abs((v[gp]-cfg['targets'][i])@norm)<4.5)
        gs=gp[near]
        if len(gs)<3:continue
        # Identify a non-collinear triangle on the actual fitted pad.
        seed=gs[np.argmin(np.linalg.norm(v[gs]-cfg['targets'][i],axis=1))]
        f1=gs[np.argmax(np.linalg.norm(v[gs]-v[seed],axis=1))];span=v[f1]-v[seed];f2=gs[np.argmax(np.linalg.norm(np.cross(v[gs]-v[seed],span),axis=1))];selected=[seed,f1,f2]
        J=c.ids[i,-1] if i<5 else c.w
        mask=T[hold,:3,:3]@norm;local=tr(G[hold,J,:3,:3])@mask
        direction=mv(G[:,J,:3,:3],local);rad=.0035
        for idx in selected:
            centers=pts[:,idx]+direction*rad;traj=centers;trajectories.append(traj);ns.append(direction);grp_index.append(i)
            if enabled:
                body=E(world,'body',name='site'+str(jj),pos=vec(centers[0]),gravcomp='1')
                for ax in np.eye(3):E(body,'joint',type='slide',axis=vec(ax))
                E(body,'inertial',mass='.004',pos='0 0 0',diaginertia='.000001 .000001 .000001');E(body,'geom',type='sphere',size=str(rad),contype='2',conaffinity='5')
            jj+=1
    model=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mj.MjData(model);mj.mj_forward(model,d);traj=np.stack(trajectories,1);norm=np.stack(ns,1);ids=np.arange(2,2+jj);digit=np.array(grp_index);pos=[];rots=[];hits=[];peak=0;gripdist=0;limit=0;steps=24
    weights=np.where(digit==0,1/3,np.where(digit==5,.09/3,1/max(1,(digit>0).__and__(digit<5).sum())))
    for i in range(len(T)):
        j=min(i+1,len(T)-1);vel=(traj[j]-traj[i])*30;touch=False
        for h in range(steps):
            if enabled:
                des=traj[i]+h/steps*(traj[j]-traj[i]);xp=d.xpos[ids];gap=des-xp;weight=ease((start+i-c.a+12)/12)
                fc=850*gap+2.8*(vel-d.qvel[6:].reshape(-1,3))-force*weight*weights[:,None]*norm[i]
                fc/=np.maximum(1,np.linalg.norm(fc,axis=1,keepdims=True)/2.5);d.xfrc_applied[ids,:3]=fc
                if i>=c.a-start:gripdist=max(gripdist,np.max(np.linalg.norm(gap,axis=1))*1000)
            for pair in range(d.ncon):
                con=d.contact[pair]
                if set(model.geom_contype[[con.geom1,con.geom2]])=={1,2}:
                    p=np.zeros(6);mj.mj_contactForce(model,d,pair,p);touch|=p[0]>.01;peak=max(peak,p[0])
            if h==0:pos.append(d.xpos[1].copy());rots.append(d.xmat[1].reshape(3,3).copy())
            mj.mj_step(model,d);mj.mj_forward(model,d)
        hits.append(touch)
    pos=np.array(pos);rots=np.array(rots);a=c.ev['motion_onset']-start;err=np.linalg.norm(pos-T[:,:3,3],axis=1)*1000;ang=deg(np.linalg.norm(matrot(tr(rots)@T[:,:3,:3]),axis=1));cov=float(np.mean(hits[a:]));rise=float((pos[:,2].max()-pos[0,2])*1000);expected=float((T[:,2,3].max()-T[0,2,3])*1000)
    res=dict(passed=bool(err[a:].max()<25 and ang[a:].max()<20 and cov>.95 and rise>expected*.9),max_error_mm=float(err[a:].max()),max_angle_deg=float(ang[a:].max()),coverage=cov,rise_mm=rise,ref_rise_mm=expected,peak_contact_N=float(peak),max_pad_compliance_mm=float(gripdist),mass_kg=mass,friction=.65,pressure_N=force,pad_count=jj,start=start,end=stop)
    if record:np.savez_compressed(c.out/(c.s+'-free.npz'),positions=pos,rotations=rots,frames=np.arange(start,stop),reference=T,hits=hits)
    return res
if __name__=='__main__':
    c=Stack(sys.argv[1],sys.argv[2]);x=np.load(c.out/'worker.npz')['local']
    for force in [2.5,4.5,6.]:
        r=measure(c,x,force);print(c.key,c.s,r,flush=True)
        if r['passed']:break

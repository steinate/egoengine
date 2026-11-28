"""Move the shoulder into a comfortable reach before contact to avoid an elbow lock/unlock."""
from replay import *
from grade import joint_limits
from scipy.ndimage import gaussian_filter1d
p=folder/'slice_supported'/k;data=dict(np.load(p/'worker.npz'));initial=data['local'];cfg=read(p/'config.json')
def solve(x,ev):
    s=ev['side'];b=ev['contact_frame'];x=x.copy();j,sh,wr=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Hand')]
    g=fk(x,prior['parents'],world);C=g[:,j];S=g[:,sh,:3,3];W=g[:,wr].copy();c=C[:,:3,3];u=unit(S-c);direction=unit(W[:,:3,3]-S);normal=unit(np.cross(u,direction));fade=ease((grid-b+78)/38)
    if s=='R':fade*=1-ease((grid-b-140)/50)
    if s=='L':
        T=np.load(objs/ev['object']/'field.npz')['T'];rel=np.eye(4);rel[:3,:3]=ev['object_relative_wrist_rotation'];rel[:3,3]=np.array(ev['object_relative_wrist_mm'])*.001
        des=T@rel;coef=ease((grid-b+16)/14);W[:,:3,3]+=(des[:,:3,3]-W[:,:3,3])*coef[:,None]
    results=[]
    for degrees in (2.5,4.5,7,9.5,12):
        y=x.copy();angle=np.deg2rad(degrees)*fade
        q=R.from_rotvec(normal*angle[:,None]).as_matrix()@C[:,:3,:3];parent=g[:,prior['parents'][j],:3,:3]
        y[:,j,:3,:3]=parent.transpose(0,2,1)@q
        ref=fk(y,prior['parents'],world);realize(y,ref,s,W)
        gs=fk(y,prior['parents'],world);err=np.linalg.norm(gs[b:,wr,:3,3]-W[b:,:3,3],axis=1).max()*1000
        m=metrics(y,s,b)
        ids=[j,sh,names.index(s+'_Forearm'),wr];ang=np.degrees(R.from_matrix((prior['rest'][ids,:3,:3].transpose(0,2,1)@y[:,ids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(y),4)
        over=np.maximum(0,ang-[43,155,165,77]).max()
        val=30*max(0,over-.8)+10*err+max(m[n]['contact']['accel_deg_f2'] for n in m)+.1*m['Hand']['contact']['step_deg']
        results.append((val,degrees,m,err,over,y))
    score,ang,ev['after'],err,over,x=min(results,key=lambda r:r[0]);ev['shoulder_advance_degrees']=ang;ev['carry_wrist_error_mm']=float(err)
    print(s,ang,err,over,ev['after']['Hand'],flush=True);return x
x=initial.copy()
for e in cfg['slice_pinch']['events']:x=solve(x,e)
d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(data,local=x));cfg.update(worker_sha256=sha(d/'worker.npz'),shoulder_solver_sha256=sha(__file__));(d/'config.json').write_text(json.dumps(cfg))

from model import *
def get(c,z):
    x=z['local'];g=fk(x,prior['parents'],z['world_transform']);s=c['s'];b=c['b'];e=c['e']
    out={}
    for n in ['Upperarm','Forearm','Hand']:
        j=names.index(s+'_'+n);pos=g[:,j,:3,3]*1000;R0=x[:,j,:3,:3];vel=np.diff(pos,axis=0);av=R.from_matrix(R0[:-1].transpose(0,2,1)@R0[1:]).as_rotvec()*180/np.pi
        acc=np.linalg.norm(np.diff(vel,axis=0),axis=1);d=np.linalg.norm(vel,axis=1)
        out[n]=dict(peak_speed_mm=round(float(d.max()),2),peak_accel_mm=round(float(acc.max()),2),peak_frame=int(acc.argmax())+1,p99_accel_mm=round(float(np.quantile(acc,.99)),2),peak_rot_step_deg=round(float(np.linalg.norm(av,axis=1).max()),2))
    return out
if __name__=='__main__':
    for k,v in [('pour_water_left_arm','ordered_phase'),('pour_water_right_arm','ordered_pour'),('pour_Baijiu_left_arm','ordered_clear'),('pour_Baijiu_right_arm','ordered_blend'),('pour_redwine_left_arm','ordered_pour'),('pour_redwine_right_arm','ordered_safe')]:
        c=context_for(k);d=folder/v/k;cfg=read(d/'config.json');cfg['world_motion_before']=get(c,c['z']);cfg['world_motion_after']=get(c,dict(np.load(d/'worker.npz')));print(k,cfg['world_motion_before']['Hand'],cfg['world_motion_after']['Hand'],flush=True);(d/'config.json').write_text(json.dumps(cfg))

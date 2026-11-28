"""Find a standing position and elbow path that expose the native turning fingertips to the recorded camera."""
from camera_arm_clearance import setup, rays
from knob_working_stance import *
V='overnight_visible_stove'

def task(k,parent=None,variant=V):
    tri,T,override=bind(k)
    s=specs[k]['windows'][0]['side'][0].upper()
    parent=parent or ('overnight_stove_stance' if s=='R' else 'overnight_stove_unloaded')
    src=worker_path(k,parent);cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform'])
    centres,tips,phase=setup(k,G,s);cost=rays(centres,tips,phase)
    e=specs[k]['windows'][0];a,b=e['start'],e['end_exclusive'];fr=np.arange(len(G))
    # Pin the fingertip trajectory throughout approach/contact. Translate the inactive arm with the trunk.
    phase_w=np.ones(len(G));side=unit((G[a,names.index(s+'_Forearm'),:3,3]-centres[a])*[1,1,0])
    lateral=np.cross([0,0,1],side);root=np.asarray(cfg['root_offset_m']);opts=[]
    js=[names.index(s+'_'+t) for t in ('Clavicle','Upperarm','Forearm','Hand')]
    for shift in [np.zeros(3),.075*side,.09*lateral,-.09*lateral,.13*side,-.10*side,[0,0,-.075],.1*side+.075*lateral]:
        if np.linalg.norm(root+shift)>.27:continue
        y=x.copy()
        rec=project(y,G,z['world_transform'],s,True,phase_w,True,forced_shift=shift,steps=310,sightline=cost)
        g=fk(y,prior['parents'],z['world_transform'])
        ang=np.rad2deg(R.from_matrix((prior['rest'][js,:3,:3].transpose(0,2,1)@y[:,js,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(y),len(js))
        ex=float(np.maximum(0,ang-[limits(names[j])[0] for j in js]).max())
        # Conservative sightline clearance with the fully occupied upper/forearm, including the garment radius.
        vals=[]
        for f in np.arange(a,b,2):
            ray=tips[f]-centres[f];ln=np.linalg.norm(ray,axis=1);ray/=ln[:,None]
            margins=[]
            for j1,j2,r in ((js[1],js[2],.065),(js[2],js[3],.048)):
                start=g[f,j1,:3,3];end=g[f,j2,:3,3];p=start+(end-start)*np.linspace(0,.91,18)[:,None]
                v=p[:,None]-centres[f];dz=np.einsum('ijd,jd->ij',v,ray);l=np.linalg.norm(v-dz[:,:,None]*ray,axis=2)
                margins.append(np.maximum(l-r,np.maximum(-dz,dz-ln+.022)).min(0))
            vals.append(np.min(margins,axis=0))
        values=np.array(vals);occlusion=float((values<0).mean());rank=(int(ex>1.1)+int(rec['max_wrist_error_mm']>1.5)+int(occlusion>.19),occlusion*120+max(0,ex-1)*5+rec['max_wrist_error_mm']*3)
        print(k,shift,rank,occlusion,ex,flush=True);opts.append((rank,y,dict(shift=np.asarray(shift).tolist(),predicted_blocked_fraction=occlusion,limit_excess_deg=ex,projection=rec)))
    _,out,rec=min(opts,key=lambda q:q[0]);d=folder/variant/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=out))
    (d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),scene_override=override,root_offset_m=(root+rec['shift']).tolist(),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),solution=rec)))
    evaluate(k,variant);assess((variant,k));print(k,summarize(k,variant)['geometry_reasons'],measure(k,variant)['trials']['1000-0.65-hand1'],flush=True);render(k,variant)

"""Export realized linked Worker joints and both sampled wrists into a full-length native motion."""
from linked_sampling import *
from carry_hand_search import arm
from girdle_reach import protract
from rollout_grip import ROOT,SSH,source,sha
import subprocess
V='overnight_rollout_mpc_girdle'
def make(k):
    items=[]
    for f in ART.glob('linked_mpc/*/'+k+'/*/trial.json'):
        q=json.loads(f.read_text())
        if q['nominal']['passed'] and q['sensitivity']['passed'] and not q['no_hand']['passed']:items.append((f,q))
    if not items:return
    src=source(k,items[0][1]['variant'],items[0][1]['worker']);z=dict(np.load(src));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);fr=np.arange(len(x));notes=[];bundle={}
    for f,q in items:
        assert q['worker']==sha(src);rig0=LinkedRig(ART/'airborne'/q['variant']/k/str(q['event'])/'probe.npz');r=Sampler(rig0);a,b=q['frames'];actual=np.load(f.with_name('executed.npz'));assert np.array_equal(actual['frame'],np.arange(a,b));cap=r.m.nu;cnt=r.m.nmocap;prev=None;ctl=[]
        for bounds,parameters in zip(q['command']['spans'],q['command']['parameters']):
            p=np.array(parameters)[None];ctl.append(r.controls(p,*bounds,previous=prev)[0]);prev=p
        ctl=np.concatenate(ctl);pos=ctl[:,cap:cap+3*cnt].reshape(-1,cnt,3);qq=ctl[:,cap+3*cnt:].reshape(-1,cnt,4)[:,:,[1,2,3,0]]
        ease=lambda u:(lambda v:v*v*(3-2*v))(u.clip(0,1))
        weight=ease((fr-a+16)/16)*ease((b+15-fr)/16);ids=np.clip(fr-a,0,b-a-1);sub=G[fr.clip(a,b-1)]
        for si,s in enumerate(rig0.sides):
            w=rig0.palms[s];goal=G[:,w].copy();target=R.from_quat(qq[:,si]).as_matrix();rotation=sub[:,w,:3,:3].transpose(0,2,1)@target[ids];goal[:,:3,:3]=goal[:,:3,:3]@R.from_rotvec(R.from_matrix(rotation).as_rotvec()*weight[:,None]).as_matrix();goal[:,:3,3]+=(pos[ids,si]-sub[:,w,:3,3])*weight[:,None];go=protract(x,G,s,goal,prior['parents'],names,fk,z['world_transform']);arm(x,go,s,goal)
        bones=actual['bone_ids'];native=z['local'][a:b,bones,:3,:3];delta=native.transpose(0,1,3,2)@actual['local_R'];rotvec=R.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(b-a,len(bones),3);x[:,bones,:3,:3]=x[:,bones,:3,:3]@R.from_rotvec((weight[:,None,None]*rotvec[ids]).reshape(-1,3)).as_matrix().reshape(len(fr),len(bones),3,3)
        gg=fk(x,prior['parents'],z['world_transform']);wrerr=max(np.linalg.norm(gg[a:b,w,:3,3]-pos[:,i],axis=1).max() for i,w in enumerate(rig0.palms.values()))*1000
        notes.append(dict(event=q['event'],frames=[a,b],probe_sha=sha(rig0.probe),executed_sha=sha(f.with_name('executed.npz')),physical_trial_sha=sha(f),command=q['command'],carry_max_error_mm=q['nominal']['max_error_mm'],physical_wrist_export_error_mm=float(wrerr),mass_kg=q['mass_kg']))
        print(k,q['event'],'wrist export residual',wrerr,flush=True)
    out=ART/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=items[0][1]['variant'],parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(Path(__file__)),events=notes)))
    dst=ROOT+'/../a1-all-grasps/'+V+'/'+k;subprocess.run(SSH+['mkdir -p '+dst],check=True);subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C',str(out/'worker.npz'),str(out/'config.json'),'aliyun:'+dst+'/'],check=True);subprocess.run(SSH+['cd '+ROOT+' && bash ../a1-contact-refit/offline.sh rollout_check.py '+k+' '+V],check=True)
if __name__=='__main__':make('stack_the_boxes_left_right')

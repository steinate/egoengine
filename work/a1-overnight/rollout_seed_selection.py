"""Select among many native hand grasps using an independently simulated, gravity-loaded CAD object for every seed."""
from pressure_patches import *
from carry_probe import build
from scipy.spatial import ConvexHull
from functools import partial
import os,sys
sys.path.insert(0,str(HERE/'physics_py310'))
import dynamic_passive as simulation
from scipy.ndimage import gaussian_filter1d
VERSION='overnight_gravity_selected'
def setup(k,j,z,e,collision_parts=None, finger_control=None):
    inputs=sorted((HERE/'airborne').glob('*/'+k+'/'+str(j)+'/meta.json'))
    if not inputs or e.get('mode') in ('push','press'):return None
    meta=read(inputs[0]);l,r=meta['frames'];side=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
    if len(meta['sides'])>1:return None
    pri=dict(np.load(inputs[0].with_name('probe.npz')));rig={key:v for key,v in pri.items() if key.startswith('obj_')};T=pri['T'];assert len(T)==r-l
    ext,ref=__import__('mesh_parts').extract(k,j);assert np.max(abs(ref[l:r]-T))<1e-6
    if collision_parts is not None:
        rig=collision_parts
    massdoc=(read(HERE/'asset_mass'/(k+'.json'))['values'].get(meta['object']) or {}).get('bodies',[])
    authored=len(massdoc)==1
    test_mass=massdoc[0]['mass_kg'] if authored else .05
    sk=skins[side];dom=sk.bones[sk.coeff[:,:,3].argmax(1)];w=names.index(side+'_Hand');corners=np.asarray(tables[k].get('corners',[]));eq=ConvexHull(corners[:,:2]).equations
    candidates=[]
    def run_candidate(y,geom,i):
        world=z['world_transform'];window=lambda f:world if world.ndim==2 else world[f]
        g=fk(y[l:r],prior['parents'],window(slice(l,r)));P=np.stack([sk.points(G)*.001 for G in g])
        model=dict(rig,T=T,b=np.array(0),e=np.array(len(T)),mass=np.array(test_mass))
        model['initial_object_twist']=np.r_[(T[1,:3,3]-T[0,:3,3])*30,R.from_matrix(T[0,:3,:3].T@T[1,:3,:3]).as_rotvec()*30]
        for name in [side+'_Hand',*[side+'_'+d+str(q) for d in DIGITS for q in (1,2,3)]]:
            cloud=P[:,dom==names.index(name)];pos=cloud.mean(1);dv=cloud-pos[:,None];rep=dv[len(dv)//2];u,_,vh=np.linalg.svd(rep.T@dv);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
            model['after_g_'+name]=rep[ConvexHull(rep).vertices];model['after_pos_'+name]=pos;model['after_rot_'+name]=(u@vh).transpose(0,2,1)
        # Screen all solutions on an initial slice. Long segments with no stable grip can diverge metres below the table.
        if finger_control is not None:
            model.update(finger_control(model,side))
        n=min(36,len(T));q=dict(model)
        if n<len(T):
            for key in model:
                if key=='T' or key.startswith(('after_pos_','after_rot_','preload_')):q[key]=model[key][:n]
            q['e']=np.array(n)
        sample=simulation.simulate(q,stage='hold');tests={'initial':sample}
        if sample['passed'] and n<len(T):tests['nominal']=simulation.simulate(model,stage='hold')
        else:tests['nominal']=sample
        if tests['nominal']['passed']:tests['weak']=simulation.simulate(dict(model,mass=np.array(test_mass if authored else .15)),stage='hold',mu=.45)
        tested=tests['nominal'];weak=tests.get('weak',tested)
        fs=np.unique(np.r_[np.linspace(max(0,a-6),b-1,18,dtype=int),a,b-1]);G=fk(y[fs],prior['parents'],window(fs));hand=np.stack([sk.points(v)*.001 for v in G])
        intrusion=1000*np.minimum(-(hand[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(corners[:,2])-hand[:,:,2]).max()
        wt=(max(0,geom[1]-.5)*2.3+8*max(0,intrusion-3)+.65*geom[0]+.20*geom[2])
        dynamic=sum(9*np.log1p(t['max_carry_error_mm']/5)+.47*t['max_carry_rotation_deg']+27*(1-t['contact_fraction']) for t in (tested,weak))
        acceptable=geom[0]==0 and geom[1]<1. and intrusion<4
        tier=0 if acceptable and tested['passed'] and weak['passed'] else 1 if tested['passed'] and weak['passed'] and intrusion<7 and geom[1]<5 else 2
        peak=max(t['peak_normal_per_contact_N'] for t in tests.values())
        if peak>80:tier=max(tier,3)
        dynamic+=15*np.log1p(max(0.,peak-20)/8)
        cost=(tier,float(wt+dynamic),float(geom[3]))
        rec=dict(seed=i,object=meta['object'],frames=[l,r],test_mass_kg=test_mass,authored_mass=authored,table_mm=float(intrusion),geometry=list(geom),trials=tests,cost=list(cost))
        candidates.append(rec);return cost,rec
    return run_candidate,candidates
def solve(k):
    if plan[k]['freeze']:return
    base='overnight_yielding_pads'
    if not worker_path(k,base).exists():base=plan[k]['variant']
    src=worker_path(k,base);z=dict(np.load(src));x=z['local'].copy();results=[];records=[]
    for j,e in enumerate(specs[k]['windows']):
        prepared=setup(k,j,z,e)
        if prepared is None:continue
        grade,bank=prepared;g=fk(x,prior['parents'],z['world_transform'])
        candidate=fit_grip(k,j,e,x,z,g,solid=True,transport=True,force_balance=True,pad_preload=True,candidate_grade=grade)
        results.append(candidate);records.append(dict(event=j,options=bank));print(k,j,candidate['dynamics']['trials'],flush=True)
    if not results:return
    out=folder/VERSION/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    (out/'config.json').write_text(json.dumps(dict(parent=base,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),native_solver=sha(HERE/'handle_ik.py'),simulator=sha(HERE/'dynamic_passive.py'),events=results,rollout_selection=records)))
    evaluate(k,VERSION);assess((VERSION,k));audit_part((k,VERSION));run_one((k,VERSION));build(k,VERSION);print('final',k,summarize(k,VERSION)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k in ['single_pick_right_arm','organize_the_brushes','stack_the_boxes_right_left','sort_the_rubbish_2l2r','collect_the_shoes','organize_the_teaboxes_language','organize_the_alarm_clocks','stack_the_boxes_left_right','sort_the_rubbish_1l1r','sort_the_rubbish_1l2r','sort_the_rubbish_2l1r','single_pick_left_arm','recovery_pick_objects_right_arm','recovery_pick_objects_left_arm','pack_in_objects_part1','stack_a_beef_sandwich']:
        try:solve(k)
        except Exception:print(k,traceback.format_exc(),flush=True)

from push import *
from check import audit
from concurrent.futures import ProcessPoolExecutor
def solve(job):
 i,shift=job;base_dir=out/'edge_trials'/str(i);cfg=json.load(open(base_dir/'config.json'));rel=np.array(cfg['wrist_in_drawer_m']);ref=np.array(cfg['finger_rotation']);world=z['world_transform'].copy();world[1,3]+=shift;G=fk(x,prior['parents'],world)
 frames=np.arange(len(x));weight=ease((frames-6)/51);goal=new@rel;goal[:,:3,3]+=new[:,:3,0]*(-.035*(1-ease((frames-35)/22)))[:,None]
 final=wrist.copy();final[:,:3,3]+=(goal[:,:3,3]-wrist[:,:3,3])*weight[:,None]
 final[:,:3,:3]=wrist[:,:3,:3]@R.from_rotvec(R.from_matrix(wrist[:,:3,:3].transpose(0,2,1)@goal[:,:3,:3]).as_rotvec()*weight[:,None]).as_matrix()
 local=x.copy();realize(local,G,'L',final);fingers(local,J,ref,weight);dest=out/'edge_stance'/f'{i}-{int(shift*100)}';dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=local,world_transform=world));cfg.update(worker_sha256=sha(dest/'worker.npz'),worker_stance_y_m=shift,approach_frames=[6,57]);(dest/'config.json').write_text(json.dumps(cfg));print(audit(dest),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:list(pool.map(solve,[(i,s) for i in [0,1,2,3,4,5,6,7,8,9,10,11] for s in [.09,.12]]))

"""Test the frozen replay contract; this does not claim to execute or evaluate new IK."""
import importlib.util,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data/pengjiaqi/egoengine-workspace/run/a1-cross-episode-check')
rows=json.loads((ROOT/'input-results.json').read_text());results=[]
for row in rows:
 d=ROOT/'frozen'/row['task'];cfg=json.loads((d/'config.json').read_text());task=json.loads((d/'task.json').read_text())
 spec=importlib.util.spec_from_file_location('frozen_replay',d/'replay.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 old_video=Path(json.loads((d/'tasks/input.json').read_text())['robot']);new_video=Path(row['verification']['release_video'])
 expected=cfg['views']['tasks'][3];module.check(old_video,expected)
 try:module.check(new_video,expected);error=None
 except ValueError as e:error=str(e)
 worker=np.load(d/'worker.npz');trajectory=np.load(Path(row['output'])/'trajectory.npz');n=len(worker['local']);new_n=len(trajectory['frame_index'])
 old_cam=np.load(d/'tasks/extrinsics.npz');cam_shapes={k:list(old_cam[k].shape) for k in old_cam.files}
 rec={'task':row['task'],'source_episode':cfg['episode'],'target_episode':row['episode'],
      'source_frames':n,'target_frames':new_n,'source_input_hash_check_passed':True,
      'frozen_video_binding_rejects_target':error is not None,'frozen_validation_error':error,
      'target_original_fields_max_error':max(row['verification']['max_abs_errors'].values()),
      'source_interaction_windows':task['events'],'source_camera_array_shapes':cam_shapes,
      'source_motion_sha256':hashlib.sha256((d/'worker.npz').read_bytes()).hexdigest(),
      'target_trajectory_sha256':row['verification']['sha256'],
      'status':'blocked_before_new_ik','new_ik_executed':False,'new_video_rendered':False,
      'reason':'Saved release is episode-bound replay. No target-episode entry or automatic regeneration of episode-bound contacts/worker/surface caches is present in this archived replay entry.'}
 results.append(rec);print(row['task'],row['episode'],'frames',n,'->',new_n,'blocked_before_new_ik',flush=True)
(ROOT/'compatibility-results.json').write_text(json.dumps(results,indent=2))

from pathlib import Path
import json,numpy as np
base=Path(__file__).resolve().parent;orig=base.parent/'a1-five-replays/water_r'
src=base/'matched_rigid/watering_plants_right_arm';src.mkdir(exist_ok=True,parents=True)
e=json.loads((orig/'episode.json').read_text());d=np.load(orig/'trajectory.npz')
np.savez_compressed(src/'trajectory.npz',**{k:d[k] for k in d},timestamp=d['published_timestamp_s'])
r=dict(episode=3,parquet=e['published_parquet'],raw=e['raw'],frames=e['steps'],legacy_stage=str(orig/'replay.usdc'),production_robot=e['release_video'])
(src/'source.json').write_text(json.dumps(r,indent=2))
paths={k.split('/')[2]:k for k in json.loads((orig/'scene-check.json').read_text())['object_matrix_max_abs']}
schema=dict(paths=paths,task_path=[dict(obj1_uid='watering_can',arm='right')],frame_status={'0/grasp':150,'0/post_grasp':165,'0/pre_place':790,'0/post_place':831})
(src/'scene.json').write_text(json.dumps(schema))
dest=base/'watering_plants_right_arm';dest.mkdir(exist_ok=True)
(dest/'looks.json').write_text(json.dumps(dict(textures={},table_color=[.47,.45,.44],unresolved=[])))

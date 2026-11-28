from audit import *
from transport import sha
root=Path.home()/'Documents/Codex/artifacts';cache=root/'a1-slender-grip';k='store_the_toothbrushes_part2'
p=cache/'final'/k;h=np.load(root/'a1-renderpeople-sample/prior.npz');z=dict(np.load(p/'worker.npz'))
corr=cache/'correction'/k;src=np.load(corr/'worker.npz')
left=[j for j,n in enumerate(h['names']) if n.split('/')[-1].startswith('L_') and j>=49]
z['local'][:,left]=src['local'][:,left]
cfg=json.loads((p/'config.json').read_text());cfg['left_pad_correction_sha256']=sha(corr/'worker.npz')
cfg['ego_mesh']='both_sleeves';cfg['sleeve_start']=.85
cfg['visual_targets']={'L':{'asset_prim':'tooth_brush','visible_object':'牙膏软管'},'R':{'asset_prim':'tooth_paste','visible_object':'牙刷柄'}}
np.savez_compressed(p/'worker.npz',**z);cfg['worker']=sha(p/'worker.npz')
(p/'config.json').write_text(json.dumps(cfg,indent=2))

"""Publish only the solved, validated cloth trajectories and their exact replay configurations."""
from cloth_render import *
import native_audit,view_audit
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pack(k):
 c=Fold(k);o=c.o;pkg=o/'cloth-pinch';pkg.mkdir(exist_ok=True)
 # Keep the input and intermediate motion separate from the final native-Worker replay.
 if not (o/'pre-sampling.npz').exists():shutil.copy2(o/'worker.npz',o/'pre-sampling.npz')
 shutil.copy2(o/'final.npz',o/'worker.npz');z=np.load(o/'worker.npz')
 assert np.array_equal(z['source_frame'],c.z['source_frame']) and np.array_equal(z['world_transform'],c.z['world_transform'])
 x=z['local'];q,events,pel=assess(c,x);G=fk(x,parents,c.W);oldG=fk(c.old,parents,c.W);oldpel=(np.ptp(oldG[:,names.index('Pelvis'),:3,3],axis=0)*1000).round(2).tolist();sha=digest(o/'worker.npz')
 for s,t in q.items():
    assert not t['bad'] and not t['cross'] and t['table_depth_mm']<.15 and t['joints']['肘横移']['max']<=8. and max(t['peak_steps'].values())<6
 assert max(pel)<.01 and not paired(G).any()
 contacts=[]
 for j,e in enumerate(events):
    assert e['opposite_sides']==e['two_pads_within_4mm']==e['frames'] and e['mid_max_mm']<.1
    contacts.append(dict(event=j,side=e['side'],start=e['begin'],end=e['end'],object='布边',thin_surface=True,contact_fraction=e['two_pads_within_4mm']/e['frames'],worst_frame=e['worst'],distance_p95_mm=round(float(c.hand[e['side']]['gap_mm'])/2,2)))
 for n in ('tasks','front','task.json'):
    if not (o/n).exists():(o/n).symlink_to(c.p/n)
 native_audit.dest=view_audit.dest=ROOT
 assert not native_audit.run(c.row)[1];view_audit.inspect(k)
 torso=read(o/'view-audit.json')['torso'];assert max(v['peak'] for v in torso.values())<1.
 source=read(c.p/'analysis.json');measurement=dict(events=events,pelvis_range_mm=pel,previous_pelvis_range_mm=oldpel,table_depth_mm={s:q[s]['table_depth_mm'] for s in 'LR'},held_pad_gap_mm={s:float(c.hand[s]['gap_mm']) for s in 'LR'},solver='SPIDER sampling with native skin/table geometric rollout',camera_source=read(c.p/c.row['recorded_view']/'source.json')['camera_source'],source_worker_sha256=source['worker_sha256'],original_cloth_sha256=read(dest/'review'/k/'tasks/render.json')['cloth_points_sha256'])
 (pkg/'camera-source.json').write_text(json.dumps(read(ROOT/'source-camera.json')[k],indent=2))
 for s in 'LR':
    for a,b in [(ROOT/('pinch-'+s+'.npz'),'pinch-'+s+'.npz'),(o/('optimizer-'+s+'.npz'),'arm-'+s+'.npz'),(o/('spider-'+s+'.json'),'spider-'+s+'.json')]:shutil.copy2(a,pkg/b)
 shutil.copy2(ROOT/(k+'-edges.npz'),pkg/'material-edges.npz');shutil.copy2(c.p/'worker.npz',pkg/'parent-worker.npz');(pkg/'measurements.json').write_text(json.dumps(measurement))
 cfg=dict(key=k,source=source['source'],worker_sha256=sha,before=source['after'],after=q,limits=source['limits'],contacts=contacts,cloth_pinch=measurement)
 (o/'analysis.json').write_text(json.dumps(cfg,ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])))
 print(k,'before pelvis',oldpel,'torso',read(o/'view-audit.json')['torso'],flush=True)
def promote(k):
 c=Fold(k);o=c.o;r=o/'rendered';v=r/'videos'/(k+'.mp4');assert digest(v)==read(v.with_suffix('.json'))['sha256']
 for name in ('analysis.json','worker.npz','native.json','bilateral.json','view-audit.json'):shutil.copy2(o/name,c.p/name)
 shutil.copytree(o/'cloth-pinch',c.p/'cloth-pinch',dirs_exist_ok=True)
 base=dest/'review'
 for view in ('tasks','front'):shutil.copytree(r/view,base/k/view,dirs_exist_ok=True)
 for media in (r/'videos').glob(k+'.*'):shutil.copy2(media,base/'videos'/media.name)
 from validate_video import check
 from visual_review import inspect
 check(base/'videos'/v.name);inspect(c.row)
if __name__=='__main__':
 for k in sys.argv[2:]:{'pack':pack,'promote':promote}[sys.argv[1]](k)

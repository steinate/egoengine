"""Check every embedded MP4 and its matching motion bundle, independently of the build."""
import base64,hashlib,io,mmap,re,json,zipfile
from pathlib import Path
from prepare import A,D
page=D/'InternData-A1-90项关节限位-独立复核.html'
read=lambda p:json.loads(p.read_bytes())
def verify(page):
 with page.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as b:
  rows=json.loads(re.search(rb'<script type="application/json" id="data">([^<]+)</script>',b)[1]);assert len(rows)==len({r['k'] for r in rows})==90
  media={};cfg={}
  for m in re.finditer(rb'<script type="application/octet-stream" id="(v|cfg|eye)-([a-zA-Z0-9_]+)">([^<]+)</script>',b):
     kind=m[1].decode();k=m[2].decode();raw=base64.b64decode(m[3],validate=True)
     if kind=='cfg':
         with zipfile.ZipFile(io.BytesIO(raw)) as z:
             c=json.loads(z.read('config.json'))
             assert z.testzip() is None and k==c['key']
             assert hashlib.sha256(z.read('worker.npz')).hexdigest()==c['worker_sha256']
             for camera in [*c['views'], *(['optional-eyes'] if c.get('worker_eye_video') else [])]:
                 receipt=json.loads(z.read(camera+'/render.json'))
                 inputs=receipt['inputs']
                 assert inputs[0]==c['worker_sha256'] and inputs[1]==hashlib.sha256(z.read(camera+'/extrinsics.npz')).hexdigest()
                 assert json.loads(z.read(camera+'/input.json'))['worker_sha256']==inputs[0]
                 if camera!='optional-eyes':
                     assert inputs==c['views'][camera]
             cfg[k]=c
     else:media[k if kind=='v' else k+'-eyes']=hashlib.sha256(raw).hexdigest()
  assert {r['k'] for r in rows if r['available']}==cfg.keys()=={k for k in media if not k.endswith('-eyes')}
  assert len(cfg)==90, f"Only {len(cfg)} of 90 complete task bundles"
  expected_eyes={r['k'] for r in rows if (A/r['k']/'eyes/camera.json').is_file() and read(A/'review'/r['k']/'eyes/render.json')['inputs'][0]==r['sha']}
  assert expected_eyes=={r['k'] for r in rows if r['supplement']}, "Missing a Worker eye recording"
  for r in rows:
     k=r['k'];c=read(A/k/'analysis.json');assert r['sha']==c['worker_sha256'] and all(not c['after'][s]['bad'] and not c['after'][s]['cross'] for s in 'LR') and not read(A/k/'bilateral.json')['frames']
     if k in cfg:
         assert cfg[k]['worker_sha256']==r['sha'] and media[k]==cfg[k]['video']['sha256']
         pub=read(A/'review/decoded'/(k+'.json'))
         assert pub['sha256']==media[k] and r['f']==pub['frames']
         for name,panel in pub['panels'].items():
             assert not panel['blank_frames'] and panel['max_frame_change']>0,(k,name,panel)
             if name=='record' and r['recorded_dark']:
                 evidence=r['recorded_dark']
                 assert evidence['robot_sha256']==cfg[k]['views']['front'][3]
                 assert panel['black_frames']==len(evidence['frames_zero_based']) and all(a<3 and abs(a-b)<1 for a,b in zip(evidence['original_luma'],evidence['panel_luma']))
             else:
                 assert panel['black_frames']==0,(k,name,panel)
     if r['supplement']:
         assert cfg[k]['worker_eye_video']['sha256']==media[k+'-eyes']
         sec=read(A/'review/decoded'/(k+'-eyes.json'));assert media[k+'-eyes']==sec['sha256'] and sec['frames']==r['f'] and not sec['panels']['worker']['blank_frames']
  print('tasks',len(rows),'embedded triplets',len(cfg),'native eye supplements',len(media)-len(cfg),'frames',sum(r['f'] for r in rows),'file bytes',page.stat().st_size)

if __name__ == "__main__":
    verify(page)

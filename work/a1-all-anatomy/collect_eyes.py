"""Pair optional native eye camera recordings with the same verified official and front passes."""
from collect import *
def update():
    eye_rows=[r for r in json.loads((A/'index.json').read_bytes()) if (A/r['key']/'eyes/camera.json').exists()];remoteeye=remote+'/eye-review'
    code="import pathlib,json,sys; p=pathlib.Path(sys.argv[1]);print(json.dumps({a.parent.parent.name:json.loads(a.read_text()) for a in p.glob('*/eyes/render.json')}))"
    result=json.loads(subprocess.check_output([*SSH,'python3 - '+remoteeye],input=code.encode()))
    for r in eye_rows:
        k=r['key'];p=A/k;dr=A/'review'/k/'eyes';dr.mkdir(exist_ok=True,parents=True);c=json.loads((p/'analysis.json').read_bytes());rec=result.get(k)
        front=A/'review'/k/'front';fr=front/'render.json'
        if not rec or not fr.is_file():continue
        frec=json.loads(fr.read_bytes());inputs=[c['worker_sha256'],hashlib.sha256((p/'eyes/extrinsics.npz').read_bytes()).hexdigest(),*r['inputs']['front'][2:]]
        if rec['inputs']!=inputs or frec['inputs'][0]!=inputs[0]:continue
        assert rec['max_pts_error_s']<.001 and rec['max_camera_matrix_error']<1e-6 and rec['frames']==r['frames']
        f=dr/'pair.mp4'
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=rec['output_sha256']:
            with f.with_suffix('.part').open('wb') as out:subprocess.run([*SSH,'cat '+remoteeye+'/'+k+'/eyes/pair.mp4'],stdout=out,check=True)
            assert hashlib.sha256(f.with_suffix('.part').read_bytes()).hexdigest()==rec['output_sha256'];os.replace(f.with_suffix('.part'),f)
        (dr/'render.json').write_text(json.dumps(rec));key=k+'-eyes'
        cfg={'views':{v:dict(robot_sha256=x['inputs'][3],video_sha256=x['output_sha256'],frames=x['frames']) for v,x in [('eyes',rec),('front',frec)]}}
        composer.compose(dict(r,key=key,recorded_view='eyes',config=cfg),{key:f,key+'-front':front/'pair.mp4'})
if __name__=='__main__':update()

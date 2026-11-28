"""Index the exact eight protected poses by verifying the original archives and displayed media receipts."""
from publish import *
def main():
    dest=D/'InternData-A1-逐任务IK';result={}
    with P.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as page:
        l,r=pub.tag(page,'data');rows=json.loads(page[l:r])
    for row in rows:
        k=row['key'];record=plan[k]
        if not record['freeze']:continue
        c=row['config'];sig=record['worker'];assert c['motion']['sha256']==sig
        out=dest/(k+'.zip')
        if 'archive' in c:
            src=D/c['archive']
            with zipfile.ZipFile(src) as arc:
                assert hashlib.sha256(arc.read('worker.npz')).hexdigest()==sig
                for suffix,view in [('',record['view']),('-front','front')]:
                    entry=json.loads(arc.read(view+'/render.json'));assert entry['output_sha256']==record['original_gallery_clips'][suffix] and entry['inputs'][0]==sig
            if not out.exists():
                with tempfile.NamedTemporaryFile(dir=dest,delete=False) as tmp:
                    with src.open('rb') as source:shutil.copyfileobj(source,tmp)
                os.replace(tmp.name,out)
        else:
            src=A/'a1-all-grasps/released'/k;assert sha(src/'worker.npz')==sig
            for suffix,view in [('',record['view']),('-front','front')]:
                rr=load(src/view/'render.json');assert rr['inputs'][0]==sig and rr['output_sha256']==record['original_gallery_clips'][suffix]
            if not out.exists():
                pub.compress(out,[(src/name,name) for name in ['config.json','worker.npz','video.json',*[view+'/'+file for view in [record['view'],'front'] for file in ['input.json','render.json','extrinsics.npz']]]]+[(HERE/'replay.py','replay.py')])
        with zipfile.ZipFile(out) as arc:
            assert arc.testzip() is None and hashlib.sha256(arc.read('worker.npz')).hexdigest()==sig
        result[k]=dict(archive=str(out.relative_to(D)),sha256=sha(out),motion=sig,video=record['triplet'])
    assert len(result)==8;save(B/'frozen-archives.json',result);print('locked archives',len(result),flush=True)
if __name__=='__main__':main()

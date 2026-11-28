"""Record the user's visual acceptance against the exact embedded sandwich videos."""
from publish import pub,art,key,d
import mmap,hashlib,base64,json,shutil
def apply():
    digest='4faea07e5b16cc9bf729738817026ac86f15148479b6dc87cb9690b0a96c5101'
    saved=pub.dl/'InternData-A1-已验收任务/02-从传送带取火腿三明治-4faea07e'
    if not saved.exists():
        assert pub.sha(d/'worker.npz')==digest
        saved.mkdir(parents=True)
        for name in ('worker.npz','video.json','config.json'):shutil.copy2(d/name,saved/name)
    video=json.loads((saved/'video.json').read_text());assert video['motion']==digest==pub.sha(saved/'worker.npz')
    receipt=dict(task=key,status='已人工验证通过',worker_sha256=digest,triplet_sha256=video['sha'],source_videos=video['source_videos'])
    for basename,clips in [('InternData-A1-A基础操作-机械臂与人手对照',dict(zip(['','-front'],video['source_videos']))),('InternData-A1-90项操作对照-分享版',{'':video['sha']})]:
        p=pub.dl/(basename+'.html')
        with p.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            match=all(hashlib.sha256(base64.b64decode(m[slice(*pub.tag(m,'media-'+key+s))])).hexdigest()==v for s,v in clips.items())
        def update(row):
            suffix=' · 已人工验证通过';row['name']=row['name'].removesuffix(suffix)
            if match:
                row.update(name=row['name']+suffix,humanReview=receipt)
                if 'qa' in row:
                    q=row['qa'];q.setdefault('prior_reasons',q['reasons']);q.update(site=True,reasons=[])
                if 'status' in row:row.update(status='已人工验证通过',reasons=[])
            elif row.pop('humanReview',None) and 'qa' in row:
                row['qa']['reasons']=row['qa'].get('prior_reasons',[]);row['qa']['site']=not bool(row['qa']['reasons'])
        pub.patch_page(p,{},update,task=key)
        if basename.endswith('分享版'):pub.compress(p.with_suffix('.zip'),[(p,p.name)])
    (saved/'approval.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
if __name__=='__main__':apply()

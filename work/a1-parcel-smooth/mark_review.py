"""Show human approval only while the embedded clip matches the approved bytes."""
from publish_basic import pub,key
from pathlib import Path
import json,mmap,base64,hashlib
def main():
    archive=pub.dl/'InternData-A1-已验收任务/01-从传送带取包裹-61458e99'
    receipt=json.loads((archive/'approval.json').read_text())
    assert receipt['task']==key and receipt['worker_sha256']==pub.sha(archive/'worker.npz')
    videos=json.loads((archive/'video.json').read_text());suffix=' · 已人工验证通过'
    for name,clips in [('InternData-A1-A基础操作-机械臂与人手对照',dict(zip(['','-front'],videos['source_videos']))),('InternData-A1-90项操作对照-分享版',{'':videos['sha']})]:
        page=pub.dl/(name+'.html')
        with page.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            yes=all(hashlib.sha256(base64.b64decode(m[slice(*pub.tag(m,'media-'+key+s))],validate=True)).hexdigest()==sha for s,sha in clips.items())
        def label(row):
            row['name']=row['name'].split(suffix)[0]+(suffix if yes else '')
            if yes:row['humanReview']={'status':'已人工验证通过','worker_sha256':receipt['worker_sha256'],'triplet_sha256':videos['sha']}
            else:row.pop('humanReview',None)
        pub.patch_page(page,{},label,task=key)
        if name.endswith('分享版'):pub.compress(page.with_suffix('.zip'),[(page,page.name)])
if __name__=='__main__':main()

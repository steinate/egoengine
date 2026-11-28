"""Show the evidence for the displayed motion in both offline galleries, including unresolved clips."""
from publish import *
def replace_page(path,records):
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        a,b=pub.tag(m,'data');rows=json.loads(m[a:b]);changed=False;patches={}
        for row in rows:
            k=row['key'];r=records[k]
            if r['frozen']:continue
            meta=dict(status=r['status'],reasons=r['reasons'],physics=r['physics'],visual=r['visual'],motion=r['worker'])
            if row.get('currentReview')!=meta:row['currentReview']=meta;changed=True
            if path==P:
                orig=row['qa'];siteissues=orig.get('sourceCameraWarnings')
                if siteissues is None:
                    siteissues=[s for s in orig.get('reasons',[]) if any(t in s for t in ('出画','入镜','遮','机位','画面','重建场景'))]
                    orig['sourceCameraWarnings']=siteissues;changed=True
                reasons_now=list(dict.fromkeys(siteissues+r['reasons']))
                if orig['reasons']!=reasons_now:orig.update(reasons=reasons_now,site=not reasons_now);changed=True
        if changed:patches[(a,b)]=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()
        def js(old,new):
            old,new=old.encode(),new.encode();i=m.find(old)
            if i<0:
                assert m.find(new)>=0
                return
            assert m.find(old,i+len(old))<0;patches[(i,i+len(old))]=new
        if path==S:
            js("$('timeline').max=x.frames-1;drawPair();","if(x.currentReview){const r=x.currentReview;$('notice').textContent=[r.status,...r.reasons,r.visual,r.physics].filter(Boolean).join(' · ')}\n  $('timeline').max = x.frames-1;drawPair();")
            js("entries.filter(x=>/^(已替换|原片通过)/.test(x.graspReview||'')).length+' 项通过本轮抓握几何复验'","entries.filter(x=>x.currentReview?.status==='新版双视角已更新').length+' 项已更新并完成双视角复验'")
        else:
            js("q('#reviewnote').textContent=note;q('#reviewnote').hidden=!note;","const checked=m.currentReview;const message=checked?[checked.status,...checked.reasons,checked.visual,checked.physics].filter(Boolean).join(' · '):note;q('#reviewnote').textContent=message;q('#reviewnote').hidden=!message;")
        if not patches:return False
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fd:
            tmp=Path(fd.name);cursor=0
            for (i,j),data in sorted(patches.items()):fd.write(m[cursor:i]);fd.write(data);cursor=j
            fd.write(m[cursor:])
    # Check exact video bytes in every locked row, and the evidence identity for the others.
    with tmp.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        a,b=pub.tag(m,'data');rows=json.loads(m[a:b])
        for row in rows:
            k=row['key']
            if records[k]['frozen']:
                sigs={'':plan[k]['triplet']} if path==S else plan[k]['original_gallery_clips']
                for suffix,sha256 in sigs.items():
                    a,b=pub.tag(m,'media-'+k+suffix);assert hashlib.sha256(base64.b64decode(m[a:b],validate=True)).hexdigest()==sha256
            else:assert row['currentReview']['motion']==records[k]['worker']
    tmp.chmod(path.stat().st_mode&0o777);os.replace(tmp,path);return True
def run():
    with (B/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);records={r['key']:r for r in load(B/'review.json')}
        replace_page(P,records)
        if replace_page(S,records):pub.compress(S.with_suffix('.zip'),[(S,S.name)])
if __name__=='__main__':run()

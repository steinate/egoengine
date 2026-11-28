"""Add the one-per-task view to the existing offline viewer without re-encoding its archive."""
import base64
import html
import json
import mmap
import os
from pathlib import Path
import tempfile
from one_per_task import ARCHIVE, DEST, read, digest


def js(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')


def header(m):
    left=m.find(b'const rows=')+len('const rows=')
    right=m.find(b', groups=',left)
    end=m.find(b', $=',right)
    return json.loads(m[left:right]),json.loads(m[right+9:end]),left,end


def merge():
    view=DEST/'每项一条-Human-Ego.html'
    ledger=read(DEST/'发布任务核对.json')
    with view.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        selected=header(m)[0]
    by_key={v['key']:v for v in ledger['sim'] if v.get('video')}
    group='每项一条 · Human ego'
    target=ARCHIVE.with_name('.一项一条-检阅.tmp.html')
    with ARCHIVE.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        original,groups,start,end=header(m)
        originals=[r for r in original if r['group']!=group]
        ids={r['sha']:r['media'] for r in original}
        count=max(ids.values())+1
        extra=[]
        for r in selected:
            if r['sha'] not in ids:
                ids[r['sha']]=count
                extra.append((count,DEST/by_key[r['key']]['video'],r['sha']))
                count+=1
            r.update(group=group,media=ids[r['sha']],name=r['name']+('〔来源待核〕' if by_key[r['key']]['status']=='来源待核' else ''))
        # Only replace the small index and UI. All existing binary payloads stay byte-identical.
        data=m.find(b'<script type="application/octet-stream">')
        last=m.rfind(b'</html>')
        assert 0<end<data<last
        head=m[end:data].decode()
        header_prefix=m[:start].decode()
        left='<!--task-coverage-->';right='<!--/task-coverage-->'
        if left in header_prefix:
            a=header_prefix.index(left);b=header_prefix.index(right,a)+len(right)
            header_prefix=header_prefix[:a]+header_prefix[b:]
        missing=[v for v in ledger['sim'] if v['status']=='待生成']
        details=''.join('<li><code>'+html.escape(v['key'])+'</code>　'+html.escape(v['reason'])+'</li>' for v in missing)
        report=left+'<details><summary>逐任务覆盖 · '+str(len(selected))+' 条检阅片，'+str(len(missing))+' 项待生成</summary><p>一条对应一个发布任务核对项。〔来源待核〕的片段可用于查看动作。微波炉的不同型号分列。</p><ol>'+details+'</ol></details>'+right
        header_prefix=header_prefix.replace('</header>','</header>'+report,1)
        groups=[group,*[g for g in groups if g!=group]]
        with target.open('wb') as out:
            out.write((header_prefix+js([*selected,*originals])+', groups='+js(groups)+head).encode())
            for i in range(data,last,8<<20):out.write(m[i:min(i+(8<<20),last)])
            for mid,p,h in extra:
                payload=p.read_bytes();assert digest(payload)==h
                out.write(b'<script type="application/octet-stream">'+base64.b64encode(payload)+f'</script><script>receive({mid})</script>\n'.encode())
            out.write(m[last:])
    return target


if __name__=='__main__':
    print(merge())

"""Replace the six pouring clips in the standalone viewer after native replay and geometry QA."""
import base64
import hashlib
import json
import mmap
import os
import sys
import tempfile
import zipfile
from pathlib import Path

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def section(data, identifier):
    marker=('id="'+identifier+'">').encode()
    start=data.find(marker)
    if start<0:
        raise ValueError(identifier)
    start+=len(marker)
    stop=data.find(b'</script>',start)
    if stop<0:
        raise ValueError(identifier)
    return start,stop

def main(selection):
    downloads=Path.home()/'Downloads'
    html=downloads/'InternData-A1-90项操作对照-分享版.html'
    archive=html.with_suffix('.zip')
    base=Path.home()/'Documents/Codex/artifacts/a1-pour-wrap-review'
    chosen=json.loads(Path(selection).read_text())
    assert set(chosen)=={f'pour_{v}_{s}_arm' for v in ('water','Baijiu','redwine') for s in ('left','right')}
    with tempfile.TemporaryDirectory() as tmp,html.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as data:
        start,end=section(data,'data');rows=json.loads(data[start:end]);assert len(rows)==90
        edits=[];results={}
        for row in rows:
            k=row['key']
            if k not in chosen:continue
            d=base/str(chosen[k])/k
            full=json.loads((d/(k+'.contact-audit.json')).read_text())
            score=json.loads((d/'scores'/(k+'.json')).read_text())
            clip=(d/'triplet.mp4').read_bytes()
            assert not score['rejections'] and not full['self_collision_frames'] and score['after']['穿目标表面']==0
            for camera in ('tasks','front'):
                receipt=json.loads((d/'smooth'/k/camera/'render.json').read_text())
                assert full['worker_sha256']==receipt['inputs'][0] and receipt['frames']==row['frames']
            missed=[e['frame'] for e in full['per_frame'] if 'opposing_digits' in e and len(e['opposing_digits'])<2]
            support=full['multi_support_frames'];hold=full['hold_frames']
            assert support==hold and not missed and full['frames']==row['frames']
            assert score['limits'][-1]['frames']==0
            target={'water':'壶把','Baijiu':'白酒瓶颈','redwine':'醒酒器颈部'}[k.split('_')[1]]
            summary=f'{target} · 指间相交 0 帧 · 拇指与至少两指对向近接 {support}/{hold} 帧'
            summary+=' · 官方机位连续出画累计 '+str(score['after']['指垫出画'])+' 帧，可切换正面对照'
            row['pourCheck']=summary
            a,b=section(data,'media-'+k);edits.append((a,b,base64.b64encode(clip)))
            results[k]=dict(source_frames=row['frames'],candidate=chosen[k],worker_sha256=full['worker_sha256'],triplet_sha256=digest(clip),check=summary,frames_outside=score['after']['指垫出画'],other_quality_status=row['status'])
        edits.append((start,end,json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()))
        needle=b"$('timeline').max=x.frames-1;"
        pos=data.find(needle)
        assert pos>=0
        if b'x.pourCheck' not in data[:pos]:
            edits.append((pos,pos,b"if(x.pourCheck)$('notice').textContent+=' | '+x.pourCheck;"))
        dest=Path(tmp)/html.name
        with dest.open('wb') as out:
            previous=0
            for a,b,block in sorted(edits):
                out.write(data[previous:a]);out.write(block);previous=b
            out.write(data[previous:])
        with dest.open('rb') as nf,mmap.mmap(nf.fileno(),0,access=mmap.ACCESS_READ) as pages:
            for row in rows:
                key=row['key'];a,b=section(pages,'media-'+key)
                if key in results:assert digest(base64.b64decode(pages[a:b],validate=True))==results[key]['triplet_sha256']
                else:
                    i,j=section(data,'media-'+key);assert pages[a:b]==data[i:j]
        packed=Path(tmp)/archive.name
        with zipfile.ZipFile(packed,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:z.write(dest,dest.name)
        with zipfile.ZipFile(packed) as z:assert z.testzip() is None
        (base/'release.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
        os.replace(packed,archive);os.replace(dest,html)
if __name__=='__main__':main(sys.argv[1])

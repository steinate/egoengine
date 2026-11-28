"""Verify the bytes of all current movies and both members of each newly compared pair."""
import base64,hashlib,json,mmap,re,sys
from pathlib import Path
from review import prior
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
report=json.loads((folder/'InternData-A1-90项三视角质检.json').read_text())
ledger=json.loads((folder/'InternData-A1-31项穿模复验.json').read_text())
with (folder/'InternData-A1-三视角同步审阅.html').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as html:
    for row in report['tasks']:
        k=row['key'];updated=report['release'][k]['updated'];accepted=ledger.get(k,{}).get('published')
        checks=[('refitted' if updated else 'media',row['video_sha256'])]
        if accepted:checks.append(('media',prior[k]['video_sha256']))
        else:assert row['video_sha256']==prior[k]['video_sha256'],k
        for prefix,digest in checks:
            header=f'<script type="application/octet-stream" id="{prefix}-{k}">'.encode()
            loc=html.find(header);assert loc>=0,k;start=loc+len(header);stop=html.find(b'</script>',start)
            assert hashlib.sha256(base64.b64decode(html[start:stop],validate=True)).hexdigest()==digest,(k,prefix)
print('Byte-verified 90 current movies and',sum(r['published'] for r in ledger.values()),'previous-publication comparisons.')

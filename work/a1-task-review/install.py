"""Install the manual review controls on the offline two-view gallery."""
import base64
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / 'Downloads'
PAGE = DOWNLOADS / 'InternData-A1-A基础操作-机械臂与人手对照.html'
LOCK = Path.home() / 'Documents/Codex/artifacts/a1-overnight/publish.lock'
PARCEL = DOWNLOADS / 'InternData-A1-已验收任务/01-从传送带取包裹-61458e99/video.json'

BAR = '''<div class="review-bar" aria-label="全库验收状态">
<span class="review-legend" data-state="approved">人工已通过 <b id="count-approved"></b></span>
<span class="review-legend" data-state="corrected" title="当前动作与已发布的接触优化 IK 记录相符">方法已修正 <b id="count-corrected"></b></span>
<span class="review-legend" data-state="untouched" title="当前成片尚无匹配的 SPIDER / ContactOpt 方法修正记录">无方法修正记录 <b id="count-untouched"></b></span>
<div class="review-tools"><button id="reviewExport">导出验收记录</button><button id="reviewImport">导入记录</button><input hidden type="file" accept=".json,application/json" id="reviewFile"></div>
<span id="reviewMessage" role="status"></span></div>'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected gallery template near ' + old[:70])
    return text.replace(old, new)


def patch(source):
    data = source.find(b'<script type="application/json" id="data">')
    tail = source.rfind(b'<script>')
    assert 0 < data < tail
    head = source[:data].decode()
    script = source[tail:].decode()
    # Replace our own injected blocks on a repeat install.
    head = re.sub(r'/\* review-controls:start \*/.*?/\* review-controls:end \*/', '', head, flags=re.S)
    head = re.sub(r'<!-- review-controls:start -->.*?<!-- review-controls:end -->', '', head, flags=re.S)
    script = re.sub(r'/\* review-controls:start \*/.*?/\* review-controls:end \*/', '', script, flags=re.S)
    offset = source.find(b'>', data) + 1
    rows = json.loads(source[offset:source.find(b'</script>', offset)])
    seeds = []
    for t in rows:
        receipt = t.get('humanReview')
        if not receipt:
            continue
        cfg, key = t['config'], t['key']
        record = receipt if 'source_videos' in receipt else json.loads(PARCEL.read_text())
        views = [cfg['views'][v]['video_sha256'] for v in (t['recorded_view'], 'front')]
        if record['source_videos'] != views or receipt['worker_sha256'] != cfg['motion']['sha256']:
            continue
        for suffix, digest in zip(('', '-front'), views):
            tag = source.find(f'id="media-{key}{suffix}"'.encode(), offset)
            assert tag >= 0
            start = source.find(b'>', tag) + 1
            assert hashlib.sha256(base64.b64decode(source[start:source.find(b'</script>', start)])).hexdigest() == digest
        seeds.append('/'.join([key, t['episode'], receipt['worker_sha256'], *views]))
    head = once(head, '</style>', '/* review-controls:start */' + (HERE/'review.css').read_text() + '/* review-controls:end */</style>')
    marker = '<div class="list" id="tasks"'
    block = BAR + '<script type="application/json" id="review-seeds">' + json.dumps(seeds) + '</script>'
    head = once(head, marker, '<!-- review-controls:start -->' + block + '<!-- review-controls:end -->' + marker)
    head = head.replace('#tasks button[aria-pressed=true]', '#tasks button[data-key][aria-pressed=true]')
    if 'visible.map(taskEntry)' not in script:
        start = script.index('visible.map(m => {')
        end = script.index('}));', start) + 2
        script = script[:start] + 'visible.map(taskEntry)' + script[end:]
        script = once(script, "q('#tasks').children", "q('#tasks').querySelectorAll('button[data-key]')")
        script = once(script, "q('#title').textContent=m.name", "q('#title').textContent=cleanName(m)")
    script = once(script, 'const groups =', '/* review-controls:start */' + (HERE/'review.js').read_text() + '/* review-controls:end */const groups =')
    return head.encode(), data, tail, script.encode()


def install():
    with LOCK.open('a') as lock, PAGE.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as source:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.fstat(f.fileno()).st_ino != PAGE.stat().st_ino:
            raise RuntimeError('Page changed; retry install')
        head, data, tail, script = patch(source)
        with tempfile.NamedTemporaryFile(dir=PAGE.parent, delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write(head)
                for i in range(data, tail, 4 << 20):
                    out.write(source[i:min(i + (4 << 20), tail)])
                out.write(script)
                out.flush()
                os.fsync(out.fileno())
                with mmap.mmap(out.fileno(), 0, access=mmap.ACCESS_READ) as check:
                    assert hashlib.sha256(memoryview(check)[len(head):-len(script)]).digest() == hashlib.sha256(memoryview(source)[data:tail]).digest()
                tmp.chmod(PAGE.stat().st_mode & 0o777)
                os.replace(tmp, PAGE)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    install()

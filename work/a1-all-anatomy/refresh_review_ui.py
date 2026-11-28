"""Refresh review controls without regenerating or changing embedded task media."""
from pathlib import Path
import argparse
import hashlib
import json
import mmap
import os
import re
import tempfile


def refresh(page: Path):
    template = Path(__file__).with_name('review.html').read_bytes()
    assert template.count(b'__ROWS__') == 1
    with page.open('rb') as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as old:
        start = old.find(b'<script type="application/octet-stream"')
        if start < 0:
            raise ValueError('No embedded media; refusing to replace this file')
        prefix = old[:start]
        rows = re.search(rb'<script type="application/json" id="data">([^<]+)</script>', prefix)
        if not rows:
            raise ValueError('Task metadata missing')
        metadata = json.loads(rows[1])
        assert len(metadata) == len({r['k'] for r in metadata})
        before = hashlib.sha256(memoryview(old)[start:]).hexdigest()
        fd, name = tempfile.mkstemp(prefix='.' + page.stem, suffix='.tmp', dir=page.parent)
        tmp = Path(name)
        try:
            with os.fdopen(fd, 'wb') as target:
                target.write(template.replace(b'__ROWS__', rows[1]))
                for pos in range(start, len(old), 4 * 1024 * 1024):
                    target.write(old[pos: min(pos + 4 * 1024 * 1024, len(old))])
                target.flush()
                os.fsync(target.fileno())
            with tmp.open('rb') as target, mmap.mmap(target.fileno(), 0, access=mmap.ACCESS_READ) as new:
                new_start = new.find(b'<script type="application/octet-stream"')
                assert hashlib.sha256(memoryview(new)[new_start:]).hexdigest() == before
                assert re.search(rb'<script type="application/json" id="data">([^<]+)</script>', new)[1] == rows[1]
            os.chmod(tmp, page.stat().st_mode & 0o777)
            os.replace(tmp, page)
        finally:
            tmp.unlink(missing_ok=True)
    print(json.dumps({'page': str(page), 'tasks': len(metadata), 'embedded_media_and_configs_sha256': before,
                      'task_metadata_unchanged': True}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page', type=Path)
    refresh(parser.parse_args().page)

"""Content-addressed source snapshots for experimental, reproducible solves.

Hashes alone cannot reproduce code after another edit. Keep the exact small
source files and a manifest; large source assets remain referenced in place.
No credentials or arbitrary process environment are collected.
"""
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(data):return hashlib.sha256(data).hexdigest()


def source_snapshot(root):
    work=Path(__file__).resolve().parents[1]
    paths={Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if name:
            path=Path(name).resolve()
            if path.suffix=='.py' and path.is_relative_to(work):paths.add(path)
    paths.update(Path(__file__).parent.glob('*.cc'))
    prior=Path(__file__).with_name('native-pinch-prior.json')
    if prior.exists():paths.add(prior)
    policy=Path(__file__).with_name('thumb-constraint-policy.json')
    if policy.exists():paths.add(policy)
    archive=Path(root)/'source-snapshots';blobs=archive/'blobs';blobs.mkdir(exist_ok=True,parents=True)
    files={}
    for path in sorted(paths):
        data=path.read_bytes();digest=sha(data);target=blobs/(digest+path.suffix)
        if not target.exists():target.write_bytes(data)
        files[str(path.relative_to(work))]=dict(sha256=digest,blob=str(target.relative_to(archive)))
    versions={}
    for name in ['numpy','scipy']:
        if name in sys.modules:versions[name]=getattr(sys.modules[name],'__version__','unknown')
    manifest=dict(files=files,python=sys.version,versions=versions,
                  scope='source snapshot; original rig, geometry and episode assets referenced separately')
    data=json.dumps(manifest,sort_keys=True,indent=2).encode();digest=sha(data)
    path=archive/(digest+'.json')
    if not path.exists():path.write_bytes(data)
    return str(path),digest


def file_receipt(path):
    path=Path(path)
    return dict(path=str(path.resolve()),sha256=sha(path.read_bytes()))

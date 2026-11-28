import base64
import json
import os
from pathlib import Path
from compose import CACHE, DOWNLOADS, SOURCE, digest, DATA

PAGE = DOWNLOADS / "InternData-A1-三视角同步审阅.html"
def build():
    entries = json.loads((CACHE/"entries.json").read_text())
    receipts = json.loads((CACHE/"index.json").read_text())
    if {r["key"] for r in entries}!=receipts.keys():raise ValueError("Incomplete batch")
    html = Path(__file__).with_name("viewer.html").read_text()
    meta=json.dumps(entries,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    html=html.replace("<!-- ENTRIES -->",'<script type="application/json" id="data">'+meta+'</script>')
    head,tail=html.split("<!-- STREAMS -->")
    candidate = PAGE.with_suffix(".new.html")
    with candidate.open("wb") as f:
        f.write(head.encode())
        for row in entries:
            k=row["key"];data=(CACHE/"videos"/(k+".mp4")).read_bytes()
            if digest(data)!=receipts[k]["sha256"]:raise ValueError("Output checksum mismatch for "+k)
            f.write(('<script type="application/octet-stream" id="media-'+k+'">').encode())
            f.write(base64.b64encode(data));f.write(b'</script>\n')
        f.write(tail.encode())
    os.replace(candidate,PAGE)
def link_from_existing():
    original=SOURCE.read_bytes()
    if b'id="tripletreview"' in original:return
    recorded=json.loads(DATA.search(original)[1])
    current=json.loads((CACHE/"entries.json").read_text())
    if recorded!=current:raise RuntimeError("Original review changed during compilation")
    anchor=b'<span id="counter">'
    assert original.count(anchor)==1
    link=('<a id="tripletreview" href="'+PAGE.name+'" style="color:#205443;font-weight:600" '
          'onclick="const selected=document.querySelector(\'#tasks button[aria-pressed=true]\');'
          'this.hash=selected?.dataset.key||\'\'">三视角同步审阅</a>').encode()
    tmp=SOURCE.with_suffix(".links.html");tmp.write_bytes(original.replace(anchor,link+anchor));os.replace(tmp,SOURCE)
if __name__=="__main__":
    import sys
    if "--link" in sys.argv:link_from_existing()
    else:build()

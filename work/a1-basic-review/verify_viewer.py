"""Exercise the self-contained file with networking disabled in a temporary Edge profile."""
from pathlib import Path
import itertools
import json
import subprocess
import tempfile
import time
from urllib.request import urlopen
import websocket

path=Path.home()/'Downloads/InternData-A1-A基础操作-机械臂与人手对照.html'
profile=Path(tempfile.mkdtemp(prefix='a1-basic-offline-'))
proc=subprocess.Popen(['/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge','--headless','--disable-gpu','--no-first-run','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(150):
        if (profile/'DevToolsActivePort').exists():break
        time.sleep(.1)
    port=(profile/'DevToolsActivePort').read_text().splitlines()[0]
    target=next(t for t in json.load(urlopen(f'http://127.0.0.1:{port}/json/list')) if t['type']=='page')
    ws=websocket.create_connection(target['webSocketDebuggerUrl'],timeout=30,suppress_origin=True);seq=itertools.count(1)
    def req(method,params):
        i=next(seq);ws.send(json.dumps(dict(id=i,method=method,params=params)))
        while True:
            x=json.loads(ws.recv())
            if x.get('id')==i:return x.get('result',x)
    def ev(script):
        r=req('Runtime.evaluate',dict(expression=script,returnByValue=True,awaitPromise=True,userGesture=True));assert 'exceptionDetails' not in r,r
        return r['result'].get('value')
    def wait(script):
        for _ in range(180):
            if ev(script):return
            time.sleep(.08)
        raise RuntimeError(script)
    req('Network.enable',{});req('Network.emulateNetworkConditions',dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
    req('Page.navigate',{'url':path.as_uri()});wait("typeof rows!=='undefined' && clip.readyState>=2")
    count=ev('rows.length');assert count==ev('buttons.length') and ev("!document.querySelector('select') && document.querySelectorAll('video').length===1")
    total=0
    for i in range(count):
        ev(f'buttons[{i}].click()')
        wait("clip.readyState>=2 && !clip.error && clip.currentSrc.startsWith('blob:') && clip.videoWidth===1280")
        assert ev('Math.abs(clip.duration-rows[index].frames/rows[index].fps)<.003 && index==='+str(i))
        assert ev("!rows[index].instruction || document.getElementById('instruction').textContent.includes(rows[index].instruction)")
        ev('clip.pause();clip.currentTime=clip.duration-.015')
        wait('!clip.seeking && clip.readyState>=2')
        assert ev('frame()===rows[index].frames-1')
        ev("document.getElementById('back').click()");wait('!clip.seeking')
        assert ev('frame()===rows[index].frames-2')
        total+=ev('rows[index].frames')
    ev("document.dispatchEvent(new KeyboardEvent('keydown',{code:'KeyN'}))");wait('clip.readyState>=2');assert ev('index===0')
    print(count,'offline videos',total,'frames, final frame and keyboard verified',flush=True)
finally:
    proc.terminate()

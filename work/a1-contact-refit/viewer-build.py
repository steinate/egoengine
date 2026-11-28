from pathlib import Path
import json,base64,os,hashlib
folder=Path(__file__).resolve().parent
def make_viewer(entries,releases,media,original,output):
    template=(folder.parent/'a1-three-view-review/viewer.html').read_text()
    controls='<div class="controls" id="revision"><strong id="versionState"></strong><button id="refit" aria-pressed="true">本轮动作</button><button id="baseline">修复前动作</button><a id="auditlink">本任务质检</a></div><p id="numbers" class="muted"></p><p id="remaining" class="muted"></p><div class="controls" id="witnesses" hidden></div>'
    template=template.replace('<section class="screen"',controls+'<section class="screen"')
    template=template.replace("function btn(text,handler)",(folder/'review-controls.js').read_text()+"\nfunction btn(text,handler)")
    template=template.replace("player.pause();const old=url,raw=atob($('media-'+x.key).textContent)","const useNew=versionControls(x);player.pause();const old=url,raw=atob($((useNew?'refitted-':'media-')+x.key).textContent)")
    template=template.replace("JSON.stringify(current.config,null,2)","JSON.stringify((!showingBase&&releases[current.key].updated)?releases[current.key].config:current.config,null,2)")
    template=template.replace("const notes=x.qa?.reasons||[];","const notes=[];")
    template=template.replace("+' 项任务';","+' 项任务 · '+Object.values(releases).filter(z=>z.updated).length+' 项更新';",1)
    if any('surfaceReview' in r for r in releases.values()):
        new_count=sum('surfaceAccepted' in r for r in releases.values())
        template=template.replace("+' 项更新';",f"+' 项含前后对照 · 穿模专项 {new_count} 项新通过';",1)
    template=template.replace("const w=(x.config.interaction_windows||[]).filter","const w=(x.config.interaction_windows||[]).map(r=>({...r,start:r.start??r.begin})).filter")
    js=lambda o:json.dumps(o,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=template.replace('<!-- ENTRIES -->','<script type="application/json" id="data">'+js(entries)+'</script><script type="application/json" id="refits">'+js(releases)+'</script>')
    head,tail=template.split('<!-- STREAMS -->');tmp=output.with_suffix('.refit-tmp.html')
    with tmp.open('wb') as f:
        f.write(head.encode())
        for row in entries:
            k=row['key']
            for name,p in [('media',original/'videos'/(k+'.mp4')),('refitted',media.get(k))]:
                if p is None:continue
                f.write(f'<script type="application/octet-stream" id="{name}-{k}">'.encode());f.write(base64.b64encode(p.read_bytes()));f.write(b'</script>\n')
        f.write(tail.encode())
    os.replace(tmp,output)

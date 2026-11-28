"""Build a standalone private review page from downloaded, verified triplets."""
import argparse
import base64
import html
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
b=json.loads((a.input/'batch.json').read_text())
items=[]
for ep in b['rule']['episodes']:
    d=a.input/ep
    cfg=json.loads((d/'config.json').read_text())
    items.append(dict(episode=ep,video='data:video/mp4;base64,'+base64.b64encode((d/'three-views.mp4').read_bytes()).decode(),
                      config=cfg,result=b['results'][ep]))
payload=json.dumps(items,ensure_ascii=False).replace('<','\\u003c')
template='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>包裹 · 任务级通用 IK 跨 episode 复核</title>
<style>body{margin:28px;background:#f4f5f0;color:#18352b;font:17px system-ui}main{max-width:1600px;margin:auto}h1{font-size:28px}button{padding:12px 20px;margin:6px;border:1px solid #9bb0a5;border-radius:8px;background:white;cursor:pointer}button.active{background:#235e49;color:white}.heads{display:grid;grid-template-columns:repeat(3,1fr);background:#18352b;color:white;text-align:center;padding:16px;border-radius:12px 12px 0 0}video{width:100%;background:#111}aside{padding:15px;background:#fff0ce;line-height:1.6}.meta{line-height:1.8}small{color:#53665b}</style>
<main><h1>从传送带取包裹 · 同一任务规则，三个 episode</h1><p>沿用机械臂抓取区域；原物体轨迹、时间轴与官方头部机位保持不变。人体固定站位由同一算法选择，无逐条手调参数。</p>
<aside>独立实验复核，未覆盖已通过版本。关节限位、速度限制及手腕/前臂代理避碰已检查；手部表面仍有穿透诊断，未通过完整几何验收，也未获人工通过。物体由原轨迹驱动，不代表真实动力学抓取成功。</aside>
<nav id="nav"></nav><div class="heads"><b>机械臂 · 原始记录</b><b>Human ego · 官方机位</b><b>Worker · 固定正面</b></div><video id="video" controls playsinline preload="metadata"></video><p class="meta" id="meta"></p><button id="config">下载该 episode 的计算结果与配置</button><p><small>共享策略：Mink 原生人体 IK + 原生手接触拟合。ContactOpt / SPIDER 的相关思路用于参考；未运行这两个项目的完整官方求解流程。三个 episode 是开发验证样本，不是独立测试集。</small></p></main>
<script>const items=PAYLOAD;let selected=0;const nav=document.getElementById('nav'),video=document.getElementById('video');function choose(i){selected=i;const t=items[i];video.src=t.video;nav.querySelectorAll('button').forEach((b,j)=>b.classList.toggle('active',i===j));document.getElementById('meta').textContent=t.episode+' · '+t.result.frames+' 帧 · 30 fps · 原轨迹/相机/时间轴校验一致 · 手指交叉帧 '+t.result.finger_cross_frames.length+' · 握持段手物穿透最大 '+t.result.hand_object_penetration_hold_max_mm.toFixed(1)+' mm（几何诊断）';}items.forEach((t,i)=>{const b=document.createElement('button');b.textContent=t.episode;b.onclick=()=>choose(i);nav.appendChild(b)});document.getElementById('config').onclick=()=>{const t=items[selected];const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(t.config,null,2)],{type:'application/json'}));a.download=t.episode+'-ik-config.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};choose(0);</script></html>'''
a.output.write_text(template.replace('PAYLOAD',payload))
print(a.output)

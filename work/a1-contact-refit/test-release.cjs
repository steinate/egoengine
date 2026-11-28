const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),os=require('node:os'),fs=require('node:fs/promises'),path=require('node:path');
(async()=>{
 const dir=process.argv[2]||path.join(os.homedir(),'Downloads');const url=pathToFileURL(path.join(dir,'InternData-A1-三视角同步审阅.html')).href;
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try{
 const p=await browser.newPage({viewport:{width:1500,height:840}}),errors=[];p.on('pageerror',e=>errors.push(e.message));
 await p.goto(url+'?frame=432#sort_the_rubbish_1l2r',{waitUntil:'load',timeout:180000});
 const stats=await p.evaluate(()=>({n:entries.length,updated:Object.values(releases).filter(v=>v.updated).length,base:document.querySelectorAll('script[id^="media-"]').length,new:document.querySelectorAll('script[id^="refitted-"]').length}));
 if(stats.n!==90||stats.base!==90||stats.updated!==stats.new)throw Error(JSON.stringify(stats));
 const ready=()=>p.waitForFunction(()=>{const v=document.querySelector('#video');return v.readyState>=2&&!v.seeking&&Math.abs(v.currentTime*30-432)<1});
 await ready();const h1=await p.locator('#versionState').innerText();await p.locator('#baseline').click();await ready();const h2=await p.locator('#versionState').innerText();
 if(h1===h2||!h2.startsWith('修复前'))throw Error('Version selection');
 await p.locator('#refit').click();await ready();
 const want=await p.evaluate(()=>releases[current.key].config.motion.sha256);const promise=p.waitForEvent('download');
 await p.locator('#config').click();const dl=await promise;const cfg=JSON.parse(await fs.readFile(await dl.path(),'utf8'));if(cfg.motion.sha256!==want)throw Error('Stale config');
 const listing=await p.evaluate(()=>entries.map(r=>[r.key,r.cat,r.frames,releases[r.key].updated]));let last='';
 for(const [key,cat,n,updated] of listing){
   if(last!==cat){await p.locator('#parts button').filter({hasText:cat}).click();last=cat}
   await p.locator('#tasks button[data-key="'+key+'"]').click();
   await p.waitForFunction(n=>{const v=document.querySelector('video');return v.readyState>=2&&v.videoWidth===1920&&v.videoHeight===360&&Math.abs(v.duration-n/30)<.001},n);
   if(updated!==await p.locator('#baseline').isVisible())throw Error('Incorrect controls '+key);
 }
 await p.locator('#parts button').filter({hasText:'基础操作'}).click();await p.locator('#tasks button[data-key="pick_the_package_on_conveyor"]').click();
 const report=await p.locator('#auditlink').getAttribute('href');await p.goto(new URL(report,url).href);
 await p.waitForFunction(()=>document.querySelectorAll('article').length===1);if(!(await p.locator('article').textContent()).includes('从传送带取包裹'))throw Error('audit deeplink');
 if(errors.length)throw Error(errors.join(' / '));console.log('Verified all 90 players,',stats.updated,'updated video pairs, same-frame version changes, task report, and current IK export.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

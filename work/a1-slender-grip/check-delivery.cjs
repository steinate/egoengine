const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {readFile}=require('node:fs/promises');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try{
  const p=await browser.newPage({acceptDownloads:true});
  await p.goto(pathToFileURL(process.argv[2]).href+'#store_the_toothbrushes_part2',{timeout:180000});
  await p.waitForFunction(()=>document.querySelector('video').readyState>=2);
  if(!(await p.locator('#reviewnote').innerText()).includes('手肘'))throw Error('Missing review note');
  const ids=await p.evaluate(()=>JSON.parse(document.querySelector('#data').textContent).filter(x=>x.slender_note).map(x=>x.key));
  if(ids.length!==8)throw Error('Wrong update count');
  for(const id of ids){
   await p.locator('[data-key="'+id+'"]').click();
   for(let i=0;i<2;i++){
    await p.waitForFunction(()=>{const v=document.querySelector('video');return !v.seeking&&v.readyState>=2&&v.videoWidth===1280});
    await p.evaluate(()=>{let v=document.querySelector('video');v.currentTime=v.duration-1/30});
    await p.waitForFunction(()=>{let v=document.querySelector('video');return !v.seeking&&v.currentTime>v.duration-.04});
    await p.locator('#frontview').click();
   }
   const promise=p.waitForEvent('download');await p.locator('#saveconfig').click();
   const d=await promise,cfg=JSON.parse(await readFile(await d.path(),'utf8'));
   if(cfg.key!==id||cfg.views.tasks.input.worker_sha256!==cfg.motion.sha256||cfg.views.front.input.worker_sha256!==cfg.motion.sha256)throw Error('IK config mismatch');
  }
  console.log('Verified 8 updated task buttons, 16 last-frame seeks, front/official switching and 8 downloadable motion configs.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

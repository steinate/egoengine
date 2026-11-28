const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');

(async()=>{
  const browser=await chromium.launch({executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',headless:true,args:['--no-first-run']});
  try {
    const context=await browser.newContext({offline:true,viewport:{width:1440,height:900}});
    const page=await context.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL(resolve(process.argv[2])).href,{waitUntil:'load',timeout:300000});
    await page.waitForFunction(()=>files.size===new Set(rows.map(r=>r.media)).size&&clip.readyState>=2,{},{timeout:120000});
    const summary=await page.evaluate(()=>({count:rows.length,media:files.size,groups,first:active.key}));
    console.log(JSON.stringify(summary), 'loaded offline');
    const n=process.argv.includes('--sample')?12:summary.count;
    for(let j=0;j<n;j++){
      const i=n===summary.count?j:Math.floor(j*(summary.count-1)/(n-1));
      const res=await page.evaluate(async i=>{
        const r=rows[i];select(r,false);
        const ready=async(fn)=>{for(let j=0;j<160;j++){if(clip.error)throw Error(clip.error.message);if(fn())return;await new Promise(r=>setTimeout(r,25))}throw Error('timeout '+r.key)};
        await ready(()=>clip.readyState>=2&&clip.currentSrc===files.get(r.media));
        if(clip.videoWidth!==r.width||clip.videoHeight!==r.height||Math.abs(clip.duration-r.duration)>Math.max(.11,1/r.fps))throw Error('metadata '+r.key+' '+[clip.duration,r.duration,clip.videoWidth,r.width]);
        // The final frame (including multi-view historical encodes) must be reachable.
        seek(r.frames-1);await ready(()=>!clip.seeking&&clip.readyState>=2);
        if(frame()!==r.frames-1)throw Error('final frame '+r.key+' '+[frame(),r.frames]);
        return r.key;
      },i);
      if(j%60===0)console.log(j,res);
    }
    await page.evaluate(()=>select(rows.find(r=>r.group===groups[0]&&r.key==='insert_the_flower_in_vase_left_arm')||rows[0],false));
    await page.waitForFunction(()=>clip.readyState>=2);
    const mark=page.locator('#marks button').first();
    if(await mark.count()){
      await mark.click();
      await page.waitForFunction(()=>!clip.seeking && frame()===active.marks[0][1]);
    }
    if(await page.evaluate(()=>scope.length<2)) {
      await page.evaluate(()=>select(rows.find(r=>r.group==='机械臂与人手 · 同步检阅'),false));
    }
    const prior=await page.locator('#title').innerText();
    await page.keyboard.press('n');
    if(await page.locator('#title').innerText()===prior)throw Error('next task');
    await page.keyboard.press('p');
    if(await page.locator('#title').innerText()!==prior)throw Error('previous task');
    await page.locator('#filter').fill('微波炉');await page.locator('#tasks button').first().click();
    if(!(await page.locator('#title').innerText()).includes('微波炉'))throw Error('global search');
    await page.locator('#filter').fill('');
    await page.locator('#groups button').first().click();
    await page.waitForFunction(()=>clip.readyState>=2 && !clip.seeking && clip.currentSrc===files.get(active.media));
    await page.evaluate(()=>seek(Math.floor(active.frames/2)));
    await page.waitForFunction(()=>clip.readyState>=2 && !clip.seeking);
    if(await page.evaluate(()=>active.panels.length===2&&rows.some(r=>r!==active&&r.group===active.group&&r.origin===active.origin&&r.key===active.key))) {
      const start=await page.evaluate(()=>{const f=frame();select(rows.find(r=>r!==active&&r.group===active.group&&r.origin===active.origin&&r.key===active.key),false);return f});
      await page.waitForFunction(f=>!clip.seeking&&clip.readyState>=2&&frame()===f&&clip.currentSrc===files.get(active.media),start);
    }
    await page.screenshot({path:'/tmp/ego-review-media/viewer.png'});
    if(errors.length)throw Error(JSON.stringify(errors));
    console.log('PASS',n,'clips, offline playback, task navigation, search, contact markers');
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

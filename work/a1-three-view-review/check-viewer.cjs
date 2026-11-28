const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {homedir}=require('node:os');
const fs=require('node:fs/promises');
const path=require('node:path');
(async()=>{
 const downloads=path.join(homedir(),'Downloads');
 const file=path.join(downloads,'InternData-A1-三视角同步审阅.html');
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try{
 const page=await browser.newPage({viewport:{width:1500,height:850}}),errors=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('requestfailed',r=>{if(!r.url().startsWith('blob:'))errors.push(r.url())});
 await page.goto(pathToFileURL(file).href,{waitUntil:'load',timeout:180000});
 const entries=await page.evaluate(()=>JSON.parse(document.querySelector('#data').textContent).map(x=>[x.key,x.cat,x.frames]));
 if(entries.length!==90 || await page.locator('script[type="application/octet-stream"]').count()!==90)throw Error('Inventory');
 let total=0,lastCat='';
 for(const [key,cat,frames] of entries){
   if(cat!==lastCat){await page.locator('#parts button').filter({hasText:cat}).click();lastCat=cat}
   await page.locator('#tasks button[data-key="'+key+'"]').click();
   await page.waitForFunction(n=>{const v=document.querySelector('video');return v.readyState>=2&&v.videoWidth===1920&&v.videoHeight===360&&Math.abs(v.duration-n/30)<.001},frames);
   const u=await page.locator('#save').getAttribute('href');
   if(!u.startsWith('blob:')||!((await page.locator('#save').getAttribute('download')).startsWith(key)))throw Error('Download '+key);
   await page.evaluate(n=>{const v=document.querySelector('video');v.pause();v.currentTime=(n-1+.08)/30},frames);
   await page.waitForFunction(n=>{const v=document.querySelector('video');return !v.seeking&&v.readyState>=2&&document.querySelector('#counter').textContent===n+' / '+n+' 帧'},frames,{timeout:8000});
   total+=frames;
 }
 await page.locator('#parts button').filter({hasText:'基础操作'}).click();
 await page.locator('#search').fill('sandwich');await page.locator('#tasks button').first().click();
 const chosen=await page.locator('#tasks button').first().getAttribute('data-key');
 await page.locator('#windows button').first().click();await page.waitForFunction(()=>document.querySelector('video').currentTime>10);
 await page.locator('#rate').selectOption('.5');if(await page.locator('video').evaluate(v=>v.playbackRate)!==.5)throw Error('rate');
 const got=page.waitForEvent('download');await page.locator('#config').click();const dl=await got;
 if(JSON.parse(await fs.readFile(await dl.path(),'utf8')).key!==chosen)throw Error('IK file');
 await page.locator('#search').fill('');await page.locator('#next').focus();await page.keyboard.press('ArrowRight');
 if((await page.locator('#tasks button[aria-pressed=true]').getAttribute('data-key'))===chosen)throw Error('keyboard');
 if(errors.length)throw Error(errors.join('; '));
 console.log('Passed',entries.length,'tasks,',total,'frames, all last frames, search, interaction seek, rate, keyboard and IK download.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

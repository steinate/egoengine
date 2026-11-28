const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try{
 const page=await browser.newPage({viewport:{width:1280,height:800}}),errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.goto(pathToFileURL(process.argv[2] || '/Users/steinate/Downloads/InternData-A1-A基础操作-机械臂与人手对照.html').href,{waitUntil:'load',timeout:180000});
 const expected={'基础操作':36,'关节机构操作':46,'抓取与放置':2,'长程操作':6};
 const parts=page.locator('#parts button'), seen=new Set();
 if(await parts.count()!==4)throw Error('partition count');
 let streams=0;
 for(const [category,count] of Object.entries(expected)){
 const tab=parts.filter({hasText:category});await tab.click();
 if(await page.locator('#tasks button').count()!==count)throw Error(category+' count');
 for(let i=0;i<count;i++){
  await page.locator('#tasks button').nth(i).click();
  const key=await page.locator('#tasks button').nth(i).getAttribute('data-key');
  if(seen.has(key))throw Error('duplicate task '+key);
  seen.add(key);
  if(!await page.locator('#player').isVisible())throw Error('Missing comparison video '+key);
  const front=page.locator('#frontview');
  if(await front.isVisible()){
   await front.click();
   await page.waitForFunction(()=>document.querySelector('#rightlabel').textContent.includes('第三人称')&&document.querySelector('video').readyState>=2);
   const entry=await page.evaluate((key)=>JSON.parse(document.querySelector('#data').textContent).find(r=>r.key===key),key);
   if(!entry.config.views.front || entry.config.views.front.frames!==entry.frames)throw Error('front config '+key);
   await page.evaluate(()=>{const v=document.querySelector('video');v.currentTime=v.duration-1/30});
   await page.waitForFunction(()=>{const v=document.querySelector('video');return !v.seeking&&v.readyState>=2&&Math.abs(v.duration-v.currentTime-1/30)<.001});
   await front.click();
   await page.waitForFunction(()=>!document.querySelector('#rightlabel').textContent.includes('第三人称')&&document.querySelector('video').readyState>=2);
   streams++;
  }
  const official=await page.evaluate(k=>JSON.parse(document.querySelector('#data').textContent).find(m=>m.key===k).official_only,key);
  if(official && (await page.locator('#angle').isVisible() || !(await page.locator('#rightlabel').textContent()).includes('官方')))throw Error('Unexpected camera '+key);
  const viewCount=official?1:/^(watering_plants|pour_redwine)_/.test(key)?3:(await page.locator('#angle').isVisible()?2:1);
  for(let view=0;view<viewCount;view++){
  if(view)await page.locator('#angle').click();
  await page.waitForFunction(()=>{const v=document.querySelector('video'),a=JSON.parse(document.querySelector('#data').textContent);const k=document.querySelector('#tasks button[aria-pressed=true]').dataset.key,m=a.find(x=>x.key===k);return v.readyState>=2&&v.videoWidth===1280&&v.videoHeight===360&&Math.abs(v.duration-m.frames/30)<.001});
  await page.evaluate(()=>{const v=document.querySelector('video');v.currentTime=v.duration-1/30});
  await page.waitForFunction(()=>{const v=document.querySelector('video');return !v.seeking&&v.readyState>=2&&v.currentTime>v.duration-.04});
  streams++;
  }
 }
 const first=await page.locator('#tasks button').first().getAttribute('data-key');
 await page.locator('#next').click();
 if(await page.locator('#tasks button[aria-pressed=true]').getAttribute('data-key')!==first)throw Error('part boundary');
 }
 if(seen.size!==90)throw Error('missing tasks');
 await parts.filter({hasText:'关节机构操作'}).click();
 if(streams!==await page.locator('script[type="application/octet-stream"]').count())throw Error('Unexpected stream count '+streams);
 await page.locator('#search').fill('storagefurniture');if(await page.locator('#tasks button').count()!==12)throw Error('search');
 await page.locator('#next').focus();
 const current=await page.locator('#title').textContent();await page.keyboard.press('ArrowRight');if(current===await page.locator('#title').textContent())throw Error('arrow navigation');
 await page.locator('#search').fill('');if(await page.locator('#tasks button').count()!==46)throw Error('category');
 if(await page.locator('#reviewlist').isVisible()){
  const held=await page.evaluate(()=>JSON.parse(document.querySelector('#data').textContent).filter(m=>m.qa?.reasons.length).map(m=>m.key));
  await page.locator('#reviewlist').click();
  const buttons=page.locator('#tasks button');
  if(await buttons.count()!==held.length)throw Error('Review list count');
  for(const key of held){
   await page.locator('#tasks button[data-key="'+key+'"]').click();
   await page.waitForFunction(()=>document.querySelector('video').readyState>=2);
   if(!await page.locator('#reviewnote').isVisible())throw Error('Missing review reason '+key);
  }
  await page.locator('#reviewlist').click();
  if(!await page.locator('#parts button[aria-pressed=true]').count())throw Error('Return from review list');
 }
 if(errors.length)throw Error(errors.join('\n'));
 console.log('Verified all',streams,'streams across',seen.size,'tasks, last-frame seek, category, search and arrow navigation.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

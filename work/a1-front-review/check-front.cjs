const {chromium} = require('playwright');
const fs = require('node:fs/promises');
const {pathToFileURL} = require('node:url');
(async () => {
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try {
  const page=await browser.newPage({acceptDownloads:true});
  const key='sort_the_rubbish_2l2r';
  await page.goto(pathToFileURL(process.argv[2]).href+'#'+key+'/front',{timeout:180000});
  await page.waitForFunction(()=>document.querySelector('#frontview').getAttribute('aria-pressed')==='true'&&document.querySelector('video').readyState>=2);
  if(await page.locator('#tasks [aria-pressed=true]').getAttribute('data-key')!==key)throw Error('Front task deep link');
  await page.evaluate(()=>document.querySelector('video').currentTime=3.5);
  await page.waitForFunction(()=>!document.querySelector('video').seeking);
  await page.locator('#frontview').click();
  await page.waitForFunction(()=>document.querySelector('#frontview').getAttribute('aria-pressed')==='false'&&document.querySelector('video').readyState>=2&&Math.abs(document.querySelector('video').currentTime-3.5)<.035);
  await page.locator('#frontview').click();
  await page.waitForFunction(()=>document.querySelector('video').readyState>=2&&Math.abs(document.querySelector('video').currentTime-3.5)<.035);
  const downloaded=page.waitForEvent('download');
  await page.locator('#saveconfig').click();
  const file=await downloaded;
  const cfg=JSON.parse(await fs.readFile(await file.path(),'utf8'));
  if(file.suggestedFilename()!==key+'.json'||cfg.key!==key||cfg.views.front.input.worker_sha256!==cfg.motion.sha256||!cfg.ik_reconstruction.seed_sha256)throw Error('Incorrect downloaded recipe');
  await page.locator('#next').click();
  await page.waitForFunction(()=>document.querySelector('#rightlabel').textContent.includes('第三人称')&&document.querySelector('video').readyState>=2);
  console.log('Verified direct frontal link, same-frame switching, next-task camera persistence, and downloadable per-task configuration.');
 } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});

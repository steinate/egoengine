const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),{homedir}=require('node:os');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'});
 try{
  const p=await browser.newPage(),errors=[];p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(homedir()+'/Downloads/InternData-A1-90项三视角质检.html').href);
  for(const [label,count] of [['不通过',78],['待复核',3],['通过',9],['全部',90]]){
   await p.getByRole('button',{name:label+' '+count,exact:true}).click();if(await p.locator('article').count()!==count)throw Error(label);
  }
  await p.locator('#tag').selectOption('物体先动');if(await p.locator('article').count()!==2)throw Error('timing');
  const article=p.locator('article').last();await article.getByText('展开三视角关键帧').click();
  await p.waitForFunction(()=>{const i=document.querySelector('article:last-child img');return i?.complete&&i.naturalWidth===570});
  await article.locator('summary').first().click();
  const a=article.locator('.issue').filter({hasText:'物体先动'}).first().locator('a').first();const url=await a.evaluate(l=>l.href);
  const v=await browser.newPage();await v.goto(url,{waitUntil:'load',timeout:120000});
  const f=Number(new URL(url).searchParams.get('frame'));
  await v.waitForFunction(f=>{const x=document.querySelector('video');return x.readyState>=2&&!x.seeking&&Math.abs(x.currentTime*30-f)<1},f);
  await v.reload({waitUntil:'load'});await v.waitForFunction(f=>Math.abs(document.querySelector('video').currentTime*30-f)<1,f);
  await v.locator('#parts button').filter({hasText:'关节机构操作'}).click();await v.locator('#tasks button[data-key="open_the_laptop"]').click();
  if(!(await v.locator('#midview').textContent()).includes('外部'))throw Error('camera label');
  if(errors.length)throw Error(errors.join(' / '));console.log('OK: status filters, two timing cases, evidence image, deep link to frame',f,', reload and external view label');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

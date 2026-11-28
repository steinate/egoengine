const releases=JSON.parse(document.querySelector('#refits').textContent);
let showingBase=new URL(location.href).searchParams.get('version')==='baseline';
function scoreLine(q){
 if(!q)return '';
 const keys=['穿目标表面','穿桌面','穿机身','物体先动','肘内偏','躯干包络'];
 const changed=keys.filter(k=>q.before[k]!==q.after[k]).map(k=>k+' '+q.before[k]+' → '+q.after[k]);
 const jerk=q.smoothness.map(m=>m.arm_jerk[1].toFixed(2));
 return [...(changed.length?['事件帧数（修复前 → 本轮）']:[]),...changed,'手臂角加加速度 P99 '+jerk.join(' → ')+' °/帧³'].join('　');
}
function versionControls(x){
 const r=releases[x.key],useNew=Boolean(r.updated&&!showingBase);
 $('refit').hidden=$('baseline').hidden=!r.updated;
 $('refit').setAttribute('aria-pressed',String(useNew));$('baseline').setAttribute('aria-pressed',String(!useNew));
 $('versionState').textContent=r.updated?(useNew?'本轮动作':'修复前动作')+' · 本轮质检'+r.status:'沿用原动作 · 质检'+r.status;
 const held=Boolean(r.surfaceReview&&!r.surfaceAccepted);
 $('refit').textContent=held?'网页当前动作':'本轮动作';
 if(held&&useNew)$('versionState').textContent='沿用上次发布 · 已发布版本质检'+r.status;
 $('numbers').textContent=(held&&r.score?'上次发布的对照。':'')+scoreLine(r.score);
 const contact=r.config?.refit?.contact_surface_samples;
 if(contact){
   const values=contact.after.map((event,i)=>{
     const earlier=contact.before[i],area='median_skin_area_within_2mm_cm2';
     return (event.side==='L'?'左手':'右手')+' F'+event.start+'–'+(event.end_exclusive-1)+' · 指掌近表面积 '+earlier[area].toFixed(1)+' → '+event[area].toFixed(1)+' cm²，指垫对向帧 '+earlier.opposed_tip_surface_pct+'% → '+event.opposed_tip_surface_pct+'%';
   });
   $('numbers').textContent+='　'+values.join('　');
 }
 $('remaining').textContent=(r.reasons.length?'本轮记录 · '+r.reasons.join('、'):'本轮几何、时序与可见性均未触发验收阈值。')+(r.reason?'　'+r.reason:'');
 if(r.surfaceReview){$('remaining').textContent=r.surfaceReview+'　'+$('remaining').textContent;}
 const witness=$('witnesses');
 const points=r.surfaceAccepted?(x.key==='heat_the_food_in_the_microwave'?[[116,'抓起食物'],[201,'接近炉口'],[240,'伸入炉腔'],[510,'左手关门']]:[[r.config.refit.inspection.witness_frame,'查看复验帧']]):[];
 witness.replaceChildren(...points.map(([i,label])=>btn(label+' · F'+i,()=>seek(i))));
 witness.hidden=points.length===0;
 witness.title='F 为从 0 开始的源帧号';
 $('auditlink').href='InternData-A1-90项三视角质检.html#'+x.key;
 return useNew;
}
function switchVersion(value){
 if(showingBase===value)return;
 const n=Math.max(0,Math.min(current.frames-1,Math.round(player.currentTime*30)));showingBase=value;pick(current);
 try{const u=new URL(location.href);u.searchParams.set('version',value?'baseline':'latest');u.searchParams.set('frame',String(n));history.replaceState(null,'',u)}catch{}
 const epoch=generation;player.addEventListener('loadedmetadata',()=>{if(generation===epoch)seek(n)},{once:true});
}
$('refit').onclick=()=>switchVersion(false);$('baseline').onclick=()=>switchVersion(true);

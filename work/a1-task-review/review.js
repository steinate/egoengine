const reviewPrefix = 'InternData-A1:human-review:v1:';
const states = {approved:'人工已通过', corrected:'方法已修正', untouched:'无方法修正记录'};
const versions = new Map();
const records = new Map();
const tasksByKey = new Map(all.map(task => [task.key, task]));
const historical = JSON.parse(document.getElementById('review-seeds').textContent);
function cleanName(task) { return task.name.replace(/\s*·\s*已人工验证通过$/, ''); }
function reviewVersion(task) {
  const c = task.config;
  return [task.key, task.episode, c.motion.sha256, c.views[task.recorded_view].video_sha256, c.views.front.video_sha256].join('/');
}
function methodCorrected(task) {
  const c = task.config;
  return Boolean(c.ik?.published_variant && c.ik.published_variant !== 'before' && c.ik.worker_sha256 === c.motion.sha256);
}
function isApproved(task) {
  const id = versions.get(task.key);
  return records.get(id)?.approved ?? historical.includes(id);
}
function stateOf(task) {
  return isApproved(task) ? 'approved' : methodCorrected(task) ? 'corrected' : 'untouched';
}
function validRecord(r) {
  return r && typeof r.approved === 'boolean' && typeof r.at === 'string' && Number.isFinite(Date.parse(r.at));
}
const storageWarning = '浏览器未能保存记录。关闭前请导出验收记录。';
function readStored(id) {
  try {
    const raw = localStorage.getItem(reviewPrefix + id);
    if (raw === null) { records.delete(id); return; }
    const r = JSON.parse(raw);
    if (!validRecord(r)) throw Error('record');
    records.set(id, r);
  } catch { q('#reviewMessage').textContent = storageWarning; }
}
for (const task of all) {
  const id = reviewVersion(task);
  versions.set(task.key, id);
  readStored(id);
}
function writeRecord(id, r) {
  records.set(id, r);
  try { localStorage.setItem(reviewPrefix + id, JSON.stringify(r)); return true; }
  catch { return false; }
}
function paintTask(entry, task) {
  const state = stateOf(task), approved = state === 'approved';
  entry.dataset.state = state;
  entry.firstElementChild.title = cleanName(task) + ' · ' + states[state];
  const action = entry.lastElementChild;
  action.setAttribute('aria-pressed', String(approved));
  action.setAttribute('aria-label', (approved ? '撤销人工通过' : '标记人工通过') + ' · ' + cleanName(task));
  action.title = action.getAttribute('aria-label');
  action.textContent = approved ? '✓ 已通过' : '标记通过';
}
function updateReviewUI() {
  const counts = {approved:0, corrected:0, untouched:0};
  for (const task of all) counts[stateOf(task)]++;
  for (const [state,count] of Object.entries(counts)) q('#count-'+state).textContent = count;
  for (const entry of q('#tasks').querySelectorAll('.task-entry')) paintTask(entry, tasksByKey.get(entry.firstElementChild.dataset.key));
}
function taskEntry(task) {
  const entry = document.createElement('span');
  entry.className = 'task-entry';
  const open = button(cleanName(task) + (task.qa?.reasons.length ? ' · 待改进' : ''), task.key === active, () => display(task));
  open.dataset.key = task.key;
  const approve = document.createElement('button');
  approve.type = 'button';
  approve.className = 'mark-review';
  approve.onclick = () => {
    const approved = !isApproved(task);
    const saved = writeRecord(versions.get(task.key), {approved, at:new Date().toISOString()});
    q('#reviewMessage').textContent = cleanName(task) + (approved ? '已标记为人工通过。' : '已撤销人工通过。') + (saved ? '' : storageWarning);
    updateReviewUI();
  };
  entry.append(open, approve);
  paintTask(entry, task);
  return entry;
}
window.addEventListener('storage', event => {
  if (event.key !== null && !event.key.startsWith(reviewPrefix)) return;
  for (const id of versions.values()) if (!event.key || event.key === reviewPrefix + id) readStored(id);
  updateReviewUI();
});
q('#reviewExport').onclick = () => {
  const rows = all.map(t => {
    const version = versions.get(t.key);
    const record = records.get(version);
    return {task:t.key, name:cleanName(t), version, state:stateOf(t), approved:isApproved(t), at:record?.at ?? null};
  });
  const blob = new Blob([JSON.stringify({schema:'a1-human-review/1',rows}, null, 2)], {type:'application/json'});
  const a = document.createElement('a');
  const url = URL.createObjectURL(blob);
  a.href=url; a.download='InternData-A1-人工验收记录.json'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
q('#reviewImport').onclick = () => q('#reviewFile').click();
q('#reviewFile').onchange = async event => {
  const file = event.target.files[0]; if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (data.schema !== 'a1-human-review/1' || !Array.isArray(data.rows)) throw Error();
    let count = 0, saved = true;
    for (const row of data.rows) {
      if (!row || versions.get(row.task) !== row.version || !validRecord(row)) continue;
      const prev = records.get(row.version);
      if (prev && Date.parse(prev.at) >= Date.parse(row.at)) continue;
      saved = writeRecord(row.version, {approved:row.approved, at:row.at}) && saved;
      count++;
    }
    updateReviewUI();
    q('#reviewMessage').textContent = '已合并 '+count+' 条当前视频版本的较新记录。' + (saved ? '' : storageWarning);
  } catch { q('#reviewMessage').textContent = '无法读取此验收文件，请选择由本页导出的 JSON。'; }
  event.target.value='';
};
updateReviewUI();

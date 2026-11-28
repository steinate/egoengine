from replay import k,v,folder,sha
from review import review
from gate import qualify
from accept import check
from frame_visibility import examine
import json
review(k,v);qualify(k,v)
out=folder/v/k;cfg=json.loads((out/'config.json').read_text());cfg['pad_visibility']=examine((k,v))[1];(out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
print('GATES',check(k,v),flush=True)

from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
proof={}
for folder in (root/'final').iterdir():
 if not folder.is_dir() or folder.name.startswith('.'):continue
 old=json.loads((root.parent/'a1-camera-release/published'/folder.name/'config.json').read_text());rows=[]
 for item in old['scene_inputs']:
    actual=sha(item['path']);assert item['sha256']==actual,(folder.name,item['path']);rows.append(dict(path=item['path'],sha256=actual))
 proof[folder.name]=rows
print(json.dumps(proof))

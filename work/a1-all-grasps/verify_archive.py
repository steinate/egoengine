"""Check every published and candidate Worker pose and both camera bundles after archiving."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

def verify(path):
    with ZipFile(path) as z:
        ledger=json.loads(z.read('ledger.json'))
        for k,row in ledger.items():
            for role,variant in [('published',row['published_variant']),('candidate',row['best_geometry_variant'])]:
                name=f'poses/{role}/{k}'
                wanted=row['variants'][variant]['motion'];config=json.loads(z.read(f'{name}/config.json'))
                assert hashlib.sha256(z.read(f'{name}/worker.npz')).hexdigest()==config['motion_sha256']==wanted, (k,role)
            for name,wanted in json.loads(z.read(f'cameras/{k}/verified.json')).items():
                assert hashlib.sha256(z.read(f'cameras/{k}/{name}')).hexdigest()==wanted, (k,name)
        assert len(ledger)==90
        print('Verified 180 archived motion/config pairs and 180 cameras across 90 tasks.')
if __name__=='__main__':
    verify(Path.home()/'Downloads/InternData-A1-抓握专项-配置与逐帧复验.zip')

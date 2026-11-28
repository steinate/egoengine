"""Keep a local copy of finished, immutable video pairs until the batch is complete."""
import time,json,subprocess,sys
from pathlib import Path
from sync import sync,root
def main():
    last=-1
    while True:
        try:sync()
        except Exception as e:print('transfer',repr(e),flush=True)
        plan=json.loads((root/'plan.json').read_text())
        done=sum((root/'tasks'/k/'render.json').is_file() and (root/'tasks'/k/'pair.mp4').is_file() for k in plan)
        if done!=last:print(done,'/',len(plan),'downloaded',flush=True);last=done
        view_keys=[k for k,v in json.loads((root/'body-view.json').read_text()).items() if v['full_body']]
        extra=sum((root/g/k/'render.json').is_file() and (root/g/k/'pair.mp4').is_file() for k in view_keys for g in ['aligned','eyes'])
        if done==len(plan) and extra==2*len(view_keys):
            subprocess.run([sys.executable,Path(__file__).with_name('publish.py')],check=True);return
        time.sleep(35)
if __name__=='__main__':main()

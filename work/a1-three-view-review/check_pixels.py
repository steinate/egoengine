"""Compare each panel against the corresponding published source over sampled frames."""
from concurrent.futures import ThreadPoolExecutor
import json,re,subprocess
from compose import CACHE
def check(row):
    key=row['key'];paths=[CACHE/'videos'/(key+'.mp4'),CACHE/'inputs'/(key+'.mp4'),CACHE/'inputs'/(key+'-front.mp4')]
    cmd=['ffmpeg','-hide_banner','-nostats','-filter_complex_threads','1']
    for p in paths:cmd+=['-threads','1','-i',str(p)]
    n=row['frames'];sel=f"select='not(mod(n,47))+eq(n,{n-1})',"
    with __import__('tempfile').TemporaryDirectory() as tmp:
        graph=f"[0:v]{sel}split=3[a][b][c];[1:v]{sel}split=2[d][e];[2:v]{sel}crop=640:360:640:0[f];"
        for i,(x,y) in enumerate(zip('abc','def')):
            graph+=f"[{x}]crop=640:360:{i*640}:0[x{i}];"
            if i<2:
                graph+=f"[{y}]crop=640:360:{i*640}:0[y{i}];";y=f'y{i}'
            graph+=f"[x{i}][{y}]ssim=stats_file={tmp}/{i}.txt[out{i}];"
        cmd+=['-filter_complex',graph[:-1],'-map','[out0]','-map','[out1]','-map','[out2]','-f','null','-']
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        from pathlib import Path
        scores=[]
        for i in range(3):
            values=[float(v) for v in re.findall(r'All:([\d.]+)',(Path(tmp)/f'{i}.txt').read_text())]
            assert len(values)==len(set(range(0,n,47))|{n-1})
            if min(values)<.96:raise ValueError((key,i,min(values)))
            scores.append(min(values))
        return dict(key=key,samples=len(values),lowest_ssim=scores)
if __name__=='__main__':
    rows=json.loads((CACHE/'entries.json').read_text());out=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(check,rows):out.append(row)
    (CACHE/'pixels.json').write_text(json.dumps(out))
    print('Compared',len(out),'tasks ·',sum(r['samples'] for r in out),'sampled timestamps · lowest panel SSIM',min(min(r['lowest_ssim']) for r in out))

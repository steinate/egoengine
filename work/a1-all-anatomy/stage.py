import sys,json,subprocess,os,tarfile
from prepare import A,remote
keys=sys.argv[2:]
archive=A/('upload-'+sys.argv[1]+'.tar')
with tarfile.open(archive,'w') as t:
    for k in keys:
        for name in ['analysis.json','worker.npz']:t.add(A/k/name,k+'/'+name)
ssh=['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun']
with archive.open('rb') as f:subprocess.run(ssh+[f'cd {remote} && tar xf -'],stdin=f,check=True)

"""Add the fixed frontal view to the server replay registry after checking its pinned inputs."""
from pathlib import Path
import hashlib,json,os,shutil,sys,subprocess
run=Path.cwd()
root=run/"a1-front-review"
reg=run/"a1-slim/published"
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def install(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(dst.suffix+".front-tmp")
    shutil.copy2(src,tmp);os.replace(tmp,dst)
def main():
    keys=read(root/"expected.json")
    jobs=[]
    for k,expected in keys.items():
        src=root/"registered"/k/"config.json"
        c=read(src); prior=read(reg/k/"config.json")
        assert c["key"]==k and c["motion"]==prior["motion"] and sha(reg/k/"worker.npz")==expected
        assert all(prior["views"][name]==view for name,view in c["views"].items() if name!="front")
        f=root/"front"/k
        v=c["views"]["front"]
        assert sha(f/"extrinsics.npz")==v["camera_sha256"] and sha(f/"pair.mp4")==v["video_sha256"]
        assert sha(root/"seeds"/k/"pre-ik-worker.npz")==c["source_sha256"]
        for name,digest in v["renderer_sha256"].items():assert sha(root/name)==digest
        jobs.append((k,src,f))
    install(root/"published-replay.py",reg/"replay.py")
    for name in ("render.py","worker_skin.py","guard.py","front_skin.py","prepare.py","joints.py"):
        install(root/name,reg/"code/a1-front-review"/name)
    for k,src,f in jobs:
        config=read(src)
        (f/"input.json").write_text(json.dumps(config["views"]["front"]["input"],ensure_ascii=False))
        receipt=read(f/"render.json");receipt["intrinsics"]="fixed centered pinhole at 640x360"
        (f/"render.json").write_text(json.dumps(receipt))
        for name in ("extrinsics.npz","framing.json","render.json"):
            install(f/name,reg/k/"views/front"/name)
        install(src,reg/k/"config.json")
        p=reg/k/"pre-ik-worker.npz"
        if not p.exists():p.symlink_to(root/"seeds"/k/"pre-ik-worker.npz")
        subprocess.run([sys.executable,reg/"replay.py",k,"--view","front","--run",run,"--out",root/"check-only","--check-only"],check=True)
    print("Registered",len(jobs),"frontal views",flush=True)
if __name__=="__main__":main()

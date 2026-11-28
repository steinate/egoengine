"""Replace this episode in the offline gallery and verify the frozen, restorable solution."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess,sys,zipfile
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"a1-slim"))
from assemble import ART,PAGE,ARCHIVE,install,read,sha,write
from resolve import apply,array_sha
from evidence import check

key="sort_the_rubbish_2l2r"
base=ART/"a1-sort-grasps";store=ART/"a1-sort-contact";out=store/"release";src=store/"incoming"
def streams(p):
    return {k:hashlib.sha256(v).digest() for k,v in re.findall(rb'id="media-([^"]+)">([^<]+)</script>',p.read_bytes())}

def stage():
    if not out.exists():shutil.copytree(base/"release",out,copy_function=os.link,ignore=shutil.ignore_patterns("*.html"))
    q=out/"final"/key
    cfg=read(base/"release/final"/key/"config.json")
    report=check(src,base/"snapshot/profiles"/key,src/"view/pair.mp4")
    old_hash=cfg["motion"]["sha256"];dg=sha(src/"worker.npz")
    view=cfg["views"]["tasks"];r=read(src/"view/render.json");m=read(src/"view/input.json")
    assert r["inputs"]==[dg,view["camera_sha256"],view["stage_sha256"],view["robot_sha256"]]
    assert r["frames"]==m["frames"]==1330 and r["max_pts_error_s"]<.001 and r["max_camera_matrix_error"]<1e-7
    assert sha(src/"view/pair.mp4")==r["output_sha256"] and sha(src/"view/extrinsics.npz")==view["camera_sha256"]
    verify=read(src/"verify.json");axes=read(src/"axes.json")
    assert verify["worker"]==dg and verify["reasons"]==["contact framing"] and read(src/"check.json")["limits_ok"]
    assert max(x["max_excess_deg"] for x in axes["after"].values())<=.1
    assert all(x["peak_deg"]<=90.02 for x in read(src/"shoulders.json").values())
    clear=read(src/"clearance.json")["after"]
    assert max(v["peak_mm"] for n,d in clear.items() if n not in ("L","R") for v in d.values())<3
    assert max(clear[s]["table_depth_mm"] for s in "LR")<3
    opp=read(src/"opposition.json");assert min(v["fraction"] for v in opp.values())>=.95
    assert read(src/"recipe.json")["motion_sha256"]==dg
    with np.load(src/"worker.npz") as data, np.load(base/"pre-ik"/key/"worker.npz") as seed, np.load(src/"ik-parameters.npz") as params:
        rec=apply(seed,params)
        assert set(data)==set(rec) and all(np.array_equal(data[n],rec[n]) for n in data)
    write(src/"object-identity.json",report)
    patches={}
    for name in ("worker.npz","recipe.json","ik-parameters.npz","check.json","axes.json","fitted.json","shoulders.json","audit.json","clearance.json","opposition.json","recorded-framing.json","motion-metrics.json","object-identity.json","identity.npz","native.npz"):
        install(src/name,q/name);patches[f"{key}/{name}"]=q/name
    for name in ("input.json","extrinsics.npz","render.json","pair.mp4"):
        install(src/"view"/name,out/"review/tasks"/key/name)
    logs=read(base/"release/sort-review.json"); item=logs[key]
    item.update(object_identity=report,clearance=read(src/"clearance.json"),wrist=verify["world_wrist"],motion_metrics=read(src/"motion-metrics.json"),normal_opposition=opp)
    for ev in item["events"]:ev["metrics"]=read(src/"audit.json")[ev["object"]]
    rel=read(base/"release/release.json");rel[key]["worker"]=dg
    hum=read(base/"release/humeral.json");hum[key]["after"]=read(src/"shoulders.json")
    vis=read(base/"release/visibility.json");vis[key]=read(src/"visibility.json")
    for name,content in [("release.json",rel),("visibility.json",vis),("humeral.json",hum),("sort-review.json",logs)]:
        write(out/name,content);patches[name]=out/name
    verify["reasons"]=[];verify.update(object_identity=report,sort_status=read(base/"release/final"/key/"verify.json")["sort_status"])
    write(q/"verify.json",verify);patches[key+"/verify.json"]=q/"verify.json"
    view.update(input=m,video_sha256=r["output_sha256"]);cfg["motion"]["sha256"]=dg
    for tag in cfg["checkpoints"]:tag["matches_release"]=False
    lineage="a1-sort-contact/finalized";method="Worker IK with object-specific approach, release clearance and recorded incidental roll"
    cfg["checkpoints"].append(dict(stage=lineage,worker_sha256=dg,matches_release=True,method=method))
    cfg.update(selected_method=method,matched_motion_path=lineage,fitted_parameters=read(src/"fitted.json"),validation=rel[key])
    cfg["solver"].update(parameters=read(src/"recipe.json"),method=method,selected_checkpoint=lineage,code_directory="code/a1-sort-contact",routing_seed="routing-seed.npz")
    cfg["solver_evidence"]["sort_grasp_review"]=item
    write(q/"config.json",cfg);patches[key+"/config.json"]=q/"config.json"
    patches[key+"/routing-seed.npz"]=base/"release/final"/key/"worker.npz"
    for file in here.glob("*.py"):patches["code/a1-sort-contact/"+file.name]=file
    archive=store/"worker-release.zip"
    with zipfile.ZipFile(base/"worker-release.zip") as old,zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as zp:
        index=json.loads(old.read("index.json"));row=next(it for it in index["tasks"] if it["key"]==key);assert row["sha256"]==old_hash
        row.update(sha256=dg,wrist=verify["world_wrist"],humeral=hum[key])
        for f in old.infolist():
            if f.filename not in patches and f.filename!="index.json":zp.writestr(f,old.read(f))
        for name,p in patches.items():zp.write(p,name)
        zp.writestr("index.json",json.dumps(index,ensure_ascii=False))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and hashlib.sha256(z.read(key+"/worker.npz")).hexdigest()==dg
    generator=here.parent/"a1-recorded-camera"
    env=dict(os.environ,A1_JOINT_ROOT=str(out),NODE_PATH=str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"))
    subprocess.run([sys.executable,generator/"publish.py","--joint-review","--joint-staging","--html-only"],env=env,check=True)
    page=out/"机械臂与人手对照.html"
    old,new=streams(PAGE),streams(page)
    assert new.keys()==old.keys() and {k for k in new if old[k]!=new[k]}=={key.encode()}
    subprocess.run(["node",generator/"check-viewer.cjs",page],env=env,check=True)
    return page,archive,q

if __name__=="__main__":
    page,archive,q=stage()
    install(page,PAGE);install(archive,ARCHIVE);install(q/"config.json",here.parent/"a1-slim/configs"/(key+".json"))
    write(ART/"a1-current-worker-release.json",dict(directory=str(out.relative_to(ART))))
    print("Published",key,flush=True)

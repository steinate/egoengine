"""Publish the additional fixed frontal camera and frozen per-task inputs as one offline release."""
from pathlib import Path
import base64, hashlib, io, json, os, re, shutil, subprocess, sys, zipfile
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"a1-slim"))
from assemble import ART, PAGE, ARCHIVE, install, read, write, sha
from resolve import apply

store=ART/"a1-front-review"
base=ART/"a1-sort-posture"
out=store/"release"
generator=here.parent/"a1-recorded-camera"
code={"render.py":here/"render.py","worker_skin.py":here.parent/"a1-sort-posture/worker_skin.py","front_skin.py":here/"front_skin.py","guard.py":here.parent/"a1-sort-posture/guard.py"}
def embedded(page):
    return {k.decode():hashlib.sha256(v).hexdigest() for k,v in re.findall(rb'id="media-([^"]+)">([^<]+)</script>',page.read_bytes())}

def publish():
    if not out.exists():
        shutil.copytree(base/"release",out,copy_function=os.link,ignore=shutil.ignore_patterns("*.html"))
    rows=sorted(p.parent.name for p in (base/"release/final").glob("*/config.json"))
    if len(rows)!=90: raise ValueError("Unexpected source task inventory")
    shared=read(store/"character-inputs.json")
    from check_video import check
    patches={"code/a1-front-review/"+name:path for name,path in code.items()}
    patches["replay.py"]=here.parent/"a1-slim/replay.py"
    patches["code/a1-front-review/prepare.py"]=here/"prepare.py"
    patches["code/a1-front-review/joints.py"]=here.parent/"a1-joint-replan/joints.py"
    patches["character-inputs.json"]=store/"character-inputs.json"
    code_hashes={name:sha(path) for name,path in code.items()}
    with zipfile.ZipFile(base/"worker-release.zip") as old:
        index=json.loads(old.read("index.json"))
        index_rows={item["key"]:item for item in index["tasks"]}
        for k in rows:
            cfg=read(base/"release/final"/k/"config.json")
            src=cfg["views"][cfg["default_view"]]
            dr=store/"incoming"/k
            check(dr)
            m=read(dr/"input.json"); r=read(dr/"render.json"); frame=read(dr/"framing.json")
            m["convention"]="OpenCV optical axes (+X right, +Y down, +Z forward) to scene world; translation in metres"
            camera=sha(dr/"extrinsics.npz")
            assert cfg["key"]==m["key"]==r["key"]==k and m["view"]=="front" and m["full_body"]
            assert m["worker_sha256"]==frame["worker_sha256"]==cfg["motion"]["sha256"]
            assert r["inputs"]==[cfg["motion"]["sha256"],camera,src["stage_sha256"],src["robot_sha256"]]
            assert r["frames"]==m["frames"]==src["frames"]==frame["frames"] and r["scene_tracks"]>0
            assert r["output_sha256"]==sha(dr/"pair.mp4") and r["max_pts_error_s"] < .001 and r["max_camera_matrix_error"]<1e-7
            assert frame["source_camera_sha256"]==src["camera_sha256"] and abs(frame["front_alignment"])>.999 and frame["roll_deg"]==0
            frame["front_alignment"]=abs(frame["front_alignment"])
            if k.startswith("fold_"):assert r["cloth_points_sha256"]
            with np.load(dr/"extrinsics.npz") as new,np.load(io.BytesIO(old.read(k+"/views/"+cfg["default_view"]+"/extrinsics.npz"))) as prev:
                for arr in ("timestamp_s","frame_index"):assert np.array_equal(new[arr],prev[arr])
                for arr in ("T_world_from_camera_usd","K_fx_fy_cx_cy"):assert np.all(new[arr]==new[arr][0])
            seed=store/"seeds"/k/"pre-ik-worker.npz"
            assert sha(seed)==cfg["source_sha256"]
            with np.load(seed) as z,np.load(io.BytesIO(old.read(k+"/ik-parameters.npz"))) as pars,np.load(io.BytesIO(old.read(k+"/worker.npz"))) as saved:
                rebuilt=apply(z,pars)
                assert set(saved)==set(rebuilt) and all(np.array_equal(saved[n],rebuilt[n]) for n in saved)
            view=dict(input=m,frames=r["frames"],camera_sha256=camera,stage_sha256=src["stage_sha256"],robot_sha256=src["robot_sha256"],video_sha256=r["output_sha256"],renderer_sha256=code_hashes,framing=frame)
            cfg["views"]["front"]=view
            index_rows[k].update(configuration=k+"/config.json",views=list(cfg["views"]),front_video_sha256=r["output_sha256"])
            cfg["front_replay_command"]=f"python3 replay.py {k} --view front --run <egoengine-workspace/run> --out <output-folder>"
            cfg["ik_reconstruction"]={"seed":"pre-ik-worker.npz","seed_sha256":cfg["source_sha256"],"coefficients":"ik-parameters.npz","coefficients_sha256":cfg["fitted_parameters"]["sha256"],"verified":"all native Worker arrays match"}
            cfg["front_character_inputs"]=shared
            write(out/"final"/k/"config.json",cfg)
            patches[k+"/config.json"]=out/"final"/k/"config.json"
            patches[k+"/pre-ik-worker.npz"]=seed
            for name in ("input.json","render.json","extrinsics.npz","pair.mp4"):
                install(dr/name,out/"review/front"/k/name)
            r["intrinsics"]="fixed centered pinhole at 640x360"
            write(out/"review/front"/k/"render.json",r)
            write(out/"review/front"/k/"input.json",m)
            write(out/"review/front"/k/"framing.json",frame)
            install(dr/"video-check.json",out/"review/front"/k/"video-check.json")
            for name in ("extrinsics.npz","render.json","framing.json","video-check.json"):
                patches[k+"/views/front/"+name]=out/"review/front"/k/name
        index["view_count"]=sum(len(item["views"]) for item in index_rows.values())
        write(store/"index.json",index)
        patches["index.json"]=store/"index.json"
        guide=store/"复现说明.txt"
        guide.write_text("""本版含 90 项任务，每个目录都保留该任务最终选定的关节动作、IK 参数、拟合前的输入动作及正面机位。
打开任务的 config.json 可以查看当前姿态和各机位的配置。views.front 为固定正面第三人称，camera_sha256 对应同目录 views/front/extrinsics.npz，其中包含时间戳、帧索引、针孔内参和相机外参。front_character_inputs 记录共用角色资产的校验值。

在已部署的 Isaac Sim 4.1 环境中，从解压目录运行下列命令。将 RUN 指向原场景、纹理、物体轨迹和机械臂录像所在的 run 目录。
RUN=/mnt/data/pengjiaqi/egoengine-workspace/run
TASK=push_the_storagefurniture_left_arm_top
python3 replay.py "$TASK" --view front --run "$RUN" --out ./front-output --check-only
python3 replay.py "$TASK" --view front --run "$RUN" --out ./front-output

复核初始动作和 IK 参数时，请选择一个新的输出文件名。resolve.py 会逐项校验重建后的全部原生动作数组。
python3 resolve.py "$TASK" --source "$TASK/pre-ik-worker.npz" --out ./reconstructed.npz

"""+old.read("复现说明.txt").decode())
        patches["复现说明.txt"]=guide
        archive=store/"worker-release.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for entry in old.infolist():
                if entry.filename not in patches:z.writestr(entry,old.read(entry))
            for name,path in patches.items():z.write(path,name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
    env=dict(os.environ,A1_JOINT_ROOT=str(out),NODE_PATH=str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"))
    subprocess.run([sys.executable,generator/"publish.py","--joint-review","--joint-staging","--html-only"],env=env,check=True)
    page=out/"机械臂与人手对照.html"
    prior=embedded(base/"release"/page.name);new=embedded(page)
    assert len(prior)==125 and len(new)==215 and all(new[k]==v for k,v in prior.items())
    assert new.keys()-prior.keys()=={k+"-front" for k in rows}
    subprocess.run(["node",generator/"check-viewer.cjs",page],check=True,env=env)
    subprocess.run(["node",here/"check-front.cjs",page],check=True,env=env)
    install(archive,ARCHIVE);install(page,PAGE)
    for k in rows:install(out/"final"/k/"config.json",here.parent/"a1-slim/configs"/(k+".json"))
    write(ART/"a1-current-worker-release.json",dict(directory=str(out.relative_to(ART))))
    assert sha(PAGE)==sha(page) and sha(ARCHIVE)==sha(archive)
    print("Installed 90 front clips, 90 fitted configs, 215 playable views.",flush=True)
if __name__=="__main__":publish()

"""Collect actual provider receipts and official result/video files by immutable episode ID."""
import argparse
import gzip
import json
import re
import subprocess
from pathlib import Path

SSH=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=8","-p","837","root@123.57.187.96"]
REMOTE="/mnt/data/pengjiaqi/egoengine-workspace/run/official-astra-pair04"
def remote(cmd):
    return subprocess.check_output(SSH+[cmd],text=True)

def receipts(run):
    totals=dict(input_tokens=0,cached_input_tokens=0,output_tokens=0,reasoning_tokens=0,total_tokens=0)
    seen=set()
    missing=[]
    for call in sorted((run/"calls").glob("*")):
        p=call/"receipts.json"
        if not p.is_file():
            if (call/"pre-inference.json").exists() and json.loads((call/"pre-inference.json").read_text())["model_responses"]==0:
                continue
            missing.append(call.name)
            continue
        for key,row in json.loads(p.read_text()).items():
            if key in seen:
                raise ValueError("Duplicate provider response ID")
            seen.add(key)
            if row["inputTokens"]+row["outputTokens"]!=row["totalTokens"]:
                raise ValueError("Provider total mismatch")
            for local,k in zip(totals,["inputTokens","cachedInputTokens","outputTokens","reasoningOutputTokens","totalTokens"]):
                totals[local]+=row[k]
    return {**totals,"responses":len(seen),"missing_receipts":missing}

def collect(root):
    names=remote(f"cd {REMOTE} && ls -d trial*/outcome.json 2>/dev/null || true").splitlines()
    rows=[]
    for name in names:
        if not re.fullmatch(r"trial[0-9]{3}_(?:human_ego|no_demo)/outcome.json",name):
            raise ValueError("Unknown run name")
        row=json.loads(remote("cat "+REMOTE+"/"+name))
        run=root/row["run_id"]
        run.mkdir(exist_ok=True)
        folder=run/"artifacts"
        folder.mkdir(exist_ok=True)
        if row["result"]:
            files=["_result.json",*row["videos"]]
            for filename in files:
                if Path(filename).name!=filename:
                    raise ValueError("Unsafe artifact path")
                target=folder/filename
                if not target.exists():
                    tmp=folder/(filename+".partial")
                    subprocess.run(["scp","-q","-P","837","root@123.57.187.96:"+row["official_directory"]+"/"+filename,str(tmp)],check=True)
                    tmp.replace(target)
        row["usage"]=receipts(run)
        if row["outcome"]=="failure":
            replies=sorted(run.glob("calls/*/response.json.gz"))
            if replies:
                output=json.loads(gzip.decompress(replies[-1].read_bytes()))["output"]
                give_up=next((item for item in output if item.get("type")=="function_call" and item.get("name")=="give_up"),None)
                if give_up:
                    row["agent_reported_failure"]=json.loads(give_up["arguments"])
        row["video_head"]=next((str(folder/p) for p in row["videos"] if "_cam_head_" in p),None)
        (run/"outcome.json").write_text(json.dumps(row,indent=2))
        rows.append(row)
    (root/"all-attempts.json").write_text(json.dumps(rows,indent=2))
    return rows

def comparison(rows,root):
    winners = {r["condition"]:r for r in rows if r["outcome"]=="success"}
    if len(winners)!=2:
        return
    paths=[]
    durations=[]
    for condition in ("no_demo","human_ego"):
        row=winners[condition]
        if row["result"]["details"]["0"]["success"] is not True or row["usage"]["missing_receipts"]:
            raise ValueError("Official success or complete receipts missing")
        file=row["video_head"]
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",file,"-f","null","-"],check=True)
        meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",file]))
        durations.append(float(meta["format"]["duration"]))
        paths+=["-i",file]
    duration=max(durations)
    vid=root/"no-demo-left__human-ego-right.mp4"
    graph=";".join(f"[{i}:v]setpts=PTS-STARTPTS,fps=25,scale=640:-2,tpad=stop_mode=clone:stop_duration={duration-d+0.1}[v{i}]" for i,d in enumerate(durations))+";[v0][v1]hstack=inputs=2[v]"
    subprocess.run(["ffmpeg","-y","-v","error",*paths,"-filter_complex",graph,"-map","[v]","-t",str(duration),"-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(vid)],check=True)
    subprocess.run(["ffmpeg","-v","error","-xerror","-i",str(vid),"-f","null","-"],check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    rows=collect(args.root)
    comparison(rows,args.root)

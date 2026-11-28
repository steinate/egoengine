"""Deliver the first successful demonstration-following run, then launch five pairs."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time

HOST = "root@123.57.187.96"
WORK = "/mnt/data/pengjiaqi/egoengine-workspace"
SCRIPTS = WORK + "/egoengine/work/robodojo-astra-ab-v4"
REMOTE = WORK + "/run/robodojo-astra-ab/v4"


def remote(cmd):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                    "-p", "837", HOST, cmd], text=True)


def download(src, dest):
    temporary = dest.with_suffix(dest.suffix+".part")
    subprocess.run(["scp", "-q", "-P", "837", HOST+":"+src, str(temporary)], check=True)
    temporary.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--diagnostic", default="diag01")
    args = parser.parse_args()
    folder = REMOTE + "/" + args.diagnostic
    while True:
        status = remote("test ! -s "+shlex.quote(folder+"/status.json")+" || cat "+shlex.quote(folder+"/status.json"))
        if status:
            break
        time.sleep(20)
    status = json.loads(status)
    delivery = args.root/"delivery"/status["run_id"]
    delivery.mkdir(parents=True, exist_ok=True)
    for name in ("status.json","demo-plan.json","harness-progress.jsonl","initial-state.json","final-state.json"):
        download(folder+"/"+name, delivery/name)
    download(folder+"/traces/"+status["run_id"]+"/layout-0/l4_inspect_transcript.json", delivery/"transcript.json")
    for src in remote("find "+shlex.quote(status["official_directory"])+" -type f -name '*.mp4'").splitlines():
        target = delivery/Path(src).name
        download(src, target)
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i",str(target),"-f","null","-"],check=True)
    if not status["valid"] or not status["official_result"]["details"]["0"]["success"]:
        print("Diagnostic did not pass",delivery,flush=True)
        return 2
    plan = json.loads((delivery/"demo-plan.json").read_text())["events"]
    expected = [(3,"right"),(5,"left"),(5,"right"),(4,"right"),(2,"right"),(1,"right")]
    actual = [(e["object_rank_small_to_large"],e["acting_hand"]) for e in plan if e["kind"]=="pick_place"]
    if actual != expected or not plan[1]["temporary_placement"] or not set(range(1,7)).issubset(status["verified_event_ids"]):
        raise SystemExit("Official success; review demonstration fidelity before batch")
    if len(list(delivery.glob("*.mp4"))) != 3:
        raise SystemExit("Missing camera videos")
    print("Successful diagnostic delivered",delivery,flush=True)
    batch = REMOTE+"/paired-"+args.diagnostic
    remote("python3 "+shlex.quote(SCRIPTS+"/paired.py")+" --workspace "+shlex.quote(WORK)+
           " --diagnostic "+shlex.quote(folder)+" --output "+shlex.quote(batch)+" > "+shlex.quote(batch+".log")+" 2>&1")
    target = args.root/"delivery"/("paired-"+args.diagnostic)
    target.mkdir(exist_ok=True)
    download(batch+"/results.json",target/"results.json")
    data=json.loads((target/"results.json").read_text())
    for record in data:
        dest = target/record["run_id"]
        dest.mkdir(exist_ok=True)
        for src in record["videos"]:
            download(src,dest/Path(src).name)
    print("Paired results and videos delivered",target,flush=True)
    for condition in ("human_ego", "no_demo"):
        group = [r for r in data if r["condition"] == condition]
        print(condition, sum(bool(r["success"]) for r in group), "/", len(group), flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
set -euo pipefail
run=/mnt/data/pengjiaqi/egoengine-workspace/run
dest="$HOME/Documents/Codex/artifacts/a1-drawer-register"
mkdir -p "$dest"
ssh -S /tmp/a1-grasp-work-%C aliyun "cd $run/a1-drawer-register && tar cf - config.json registration.json registration.npz worker.npz replay.usda scene-check.json tasks/{extrinsics.npz,render.json,pair.mp4} front/{extrinsics.npz,render.json,pair.mp4}" | tar xf - -C "$dest"
ffmpeg -loglevel error -y -i "$dest/tasks/pair.mp4" -i "$dest/front/pair.mp4" -filter_complex '[1:v]crop=640:360:640:0[f];[0:v][f]hstack,setsar=1' -an -c:v libx264 -crf 16 -preset veryfast -movflags +faststart "$dest/triplet.mp4"
ffmpeg -loglevel error -y -i "$dest/triplet.mp4" -vf "select='eq(n,0)+eq(n,58)+eq(n,123)+eq(n,146)',scale=1080:-1,tile=1x4" -frames:v 1 "$dest/check.jpg"
ffprobe -v error -show_entries stream=width,height,nb_frames,duration -of csv=p=0 "$dest/triplet.mp4"

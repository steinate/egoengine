set -eu
k="$1"; v="$2"; root="/Users/steinate/Documents/Codex/artifacts/a1-grasp-side"; mkdir -p "$root/pour-$v"
ssh -o ProxyJump=none aliyun "cd /mnt/data/pengjiaqi/egoengine-workspace/run/a1-grasp-side/pour-$v && tar -czf - final/$k/{worker.npz,feature-check.json,verify.json,check.json,axes.json,side-validation.json,publication.json} review/tasks/$k/{pair.mp4,render.json,input.json,extrinsics.npz}" | tar -xzf - -C "$root/pour-$v"
ffmpeg -hide_banner -loglevel error -i "$root/pour-$v/review/tasks/$k/pair.mp4" -vf "select='eq(n,89)+eq(n,170)+eq(n,299)+eq(n,515)',scale=760:-1,tile=1x4" -frames:v 1 -y "$root/$k-inspect.jpg"

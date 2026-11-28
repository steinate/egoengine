set -eu
k="$1";v="$2";root="/Users/steinate/Documents/Codex/artifacts/a1-grasp-side"
ssh -o ProxyJump=none aliyun "cd /mnt/data/pengjiaqi/egoengine-workspace/run/a1-grasp-side/pour-$v && tar -czf - review/detail/$k/{pair.mp4,render.json,input.json,extrinsics.npz}" | tar -xzf - -C "$root/pour-$v"
ffmpeg -hide_banner -loglevel error -i "$root/pour-$v/review/detail/$k/pair.mp4" -vf "select='eq(n,89)+eq(n,170)+eq(n,299)+eq(n,515)',crop=640:360:640:0,scale=330:-1,tile=2x2" -frames:v 1 -y "$root/$k-detail.jpg"

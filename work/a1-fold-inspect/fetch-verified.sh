#!/bin/bash
set -eu
set -o pipefail
task=$1
version=$2
case $task in fold_short_shirts|fold_short_pants) ;; *) exit 2;; esac
[[ $version =~ ^[A-Za-z0-9]+$ ]] || exit 2
source_dir=/mnt/data/pengjiaqi/egoengine-workspace/run/a1-fold-release/$version
destination="$HOME/Documents/Codex/artifacts/a1-grasp-side/fold-$version"
mkdir -p "$destination/review"
ssh aliyun "cd $source_dir && test -s tasks/$task/render.json && tar -czf - final/$task" | tar -xzf - -C "$destination"
ssh aliyun "cd $source_dir && tar -czf - tasks/$task/{pair.mp4,input.json,extrinsics.npz,render.json}" | tar -xzf - -C "$destination/review"

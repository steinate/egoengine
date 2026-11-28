#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
here="$PWD/a1-recorded-camera"
kind=$1
mapfile -t keys < <(cd "$here" && ls -d "$kind"/*)
for ((j=0;j<${#keys[@]};j+=4)); do
  bash run_env41.sh "$here/render.py" "${keys[@]:j:4}" || true
done

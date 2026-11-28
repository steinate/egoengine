#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
p=$PWD
while (( $# )); do
  k=$1
  version=$2
  shift 2
  bash ../run_env41.sh "$p/render.py" "$k" --delivery --variant "$version" > "$k-$version/render.log" 2>&1
  echo "FINISHED $k $version"
done

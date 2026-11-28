#!/usr/bin/env bash
set -eu
key=$1
source_variant=$2
version=stable-front-$3
mkdir -p "$key-$version"
for f in worker.npz retarget.json; do
    ln -snf "../$key-$source_variant/$f" "$key-$version/$f"
done
bash render_motion_set.sh "$key" "$version"

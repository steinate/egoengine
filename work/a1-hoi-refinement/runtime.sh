#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
r=$(dirname "$d")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export PYTHONPATH="$r/a1-articulation:$r/human41:$r/task-audit/python:$r/env/python310:$r/runtime41/kit/exts/omni.usd.libs:$r/runtime41/exts/omni.isaac.ml_archive/pip_prebundle"
export LD_LIBRARY_PATH="$r/env/system/usr/lib/x86_64-linux-gnu:$r/runtime41/kit/exts/omni.usd.libs/bin:$r/runtime41/kit"
exec "$r/runtime41/kit/python/bin/python3" "$@"

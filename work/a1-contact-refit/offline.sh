#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/env/python310:$root/runtime41/kit/exts/omni.usd.libs"
export LD_LIBRARY_PATH="$root/runtime41/kit/exts/omni.usd.libs/bin:$root/runtime41/kit"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$root/runtime41/kit/python/bin/python3" -u "$@"

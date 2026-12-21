#!/usr/bin/env bash
set -euo pipefail
FINAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL_OUT="$FINAL_DIR/finaltrain_outputs"
FINAL_PY="${NAKDONG_PYTHON:-$(command -v python3)}"
[[ -x "$FINAL_PY" ]] || { echo "Validated WSL Python missing" >&2; exit 31; }
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$FINAL_OUT/cache"
export CUDA_CACHE_PATH="$FINAL_OUT/cache/cuda"
export TMPDIR="$FINAL_OUT/tmp"
export MPLCONFIGDIR="$FINAL_OUT/cache/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
FINAL_SITE="$($FINAL_PY -B -c 'import site; print(site.getsitepackages()[0])')"
FINAL_LIBS=()
for path in "$FINAL_SITE"/nvidia/*/lib "$FINAL_SITE"/cuquantum/lib; do
  [[ ! -d "$path" ]] || FINAL_LIBS+=("$path")
done
if [[ ${#FINAL_LIBS[@]} -gt 0 ]]; then
  FINAL_JOINED="$(IFS=:; echo "${FINAL_LIBS[*]}")"
  export LD_LIBRARY_PATH="$FINAL_JOINED:${LD_LIBRARY_PATH:-}"
fi
export CUQUANTUM_SDK="$FINAL_SITE/cuquantum"
exec "$FINAL_PY" -B "$FINAL_DIR/M2_FinalTrain.py"

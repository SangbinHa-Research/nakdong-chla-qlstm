#!/usr/bin/env bash
set -euo pipefail
M1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIRM_OUT="$M1_DIR/confirm_outputs"
PY="${NAKDONG_PYTHON:-$(command -v python3)}"
[[ -x "$PY" ]] || { echo "Validated WSL Python missing" >&2; exit 31; }
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$CONFIRM_OUT/cache"
export CUDA_CACHE_PATH="$CONFIRM_OUT/cache/cuda"
export TMPDIR="$CONFIRM_OUT/tmp"
export MPLCONFIGDIR="$CONFIRM_OUT/cache/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
SITE="$($PY -B -c 'import site; print(site.getsitepackages()[0])')"
LIBS=()
for path in "$SITE"/nvidia/*/lib "$SITE"/cuquantum/lib; do
  [[ ! -d "$path" ]] || LIBS+=("$path")
done
if [[ ${#LIBS[@]} -gt 0 ]]; then
  JOINED="$(IFS=:; echo "${LIBS[*]}")"
  export LD_LIBRARY_PATH="$JOINED:${LD_LIBRARY_PATH:-}"
fi
export CUQUANTUM_SDK="$SITE/cuquantum"
exec "$PY" -B "$M1_DIR/M1_Confirm.py" "$@"

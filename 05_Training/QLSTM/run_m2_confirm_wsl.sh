#!/usr/bin/env bash
set -euo pipefail
CONFIRM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIRM_OUT="$CONFIRM_DIR/confirm_outputs"
CONFIRM_PY="${NAKDONG_PYTHON:-$(command -v python3)}"
CONFIRM_MODE="${1:-run}"
[[ -x "$CONFIRM_PY" ]] || { echo "Validated WSL Python missing" >&2; exit 31; }
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$CONFIRM_OUT/cache"
export CUDA_CACHE_PATH="$CONFIRM_OUT/cache/cuda"
export TMPDIR="$CONFIRM_OUT/tmp"
export MPLCONFIGDIR="$CONFIRM_OUT/cache/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
CONFIRM_SITE="$($CONFIRM_PY -B -c 'import site; print(site.getsitepackages()[0])')"
CONFIRM_LIBS=()
for path in "$CONFIRM_SITE"/nvidia/*/lib "$CONFIRM_SITE"/cuquantum/lib; do
  [[ ! -d "$path" ]] || CONFIRM_LIBS+=("$path")
done
if [[ ${#CONFIRM_LIBS[@]} -gt 0 ]]; then
  CONFIRM_JOINED="$(IFS=:; echo "${CONFIRM_LIBS[*]}")"
  export LD_LIBRARY_PATH="$CONFIRM_JOINED:${LD_LIBRARY_PATH:-}"
fi
export CUQUANTUM_SDK="$CONFIRM_SITE/cuquantum"
if [[ "$CONFIRM_MODE" == "checks" ]]; then
  exec "$CONFIRM_PY" -B "$CONFIRM_DIR/M2_Confirm_Checks.py" suite
fi
exec "$CONFIRM_PY" -B "$CONFIRM_DIR/M2_Confirm.py" "$CONFIRM_MODE"


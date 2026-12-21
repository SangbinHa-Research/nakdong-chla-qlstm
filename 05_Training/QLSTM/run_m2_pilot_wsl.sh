#!/usr/bin/env bash
set -euo pipefail
PILOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_OUT="$PILOT_DIR/pilot_outputs"
PILOT_PY="${NAKDONG_PYTHON:-$(command -v python3)}"
[[ -x "$PILOT_PY" ]] || { echo "Validated WSL Python missing" >&2; exit 31; }
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PILOT_OUT/cache"
export CUDA_CACHE_PATH="$PILOT_OUT/cache/cuda"
export TMPDIR="$PILOT_OUT/tmp"
export MPLCONFIGDIR="$PILOT_OUT/cache/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
PILOT_SITE="$($PILOT_PY -B -c 'import site; print(site.getsitepackages()[0])')"
PILOT_LIBS=()
for path in "$PILOT_SITE"/nvidia/*/lib "$PILOT_SITE"/cuquantum/lib; do
  [[ ! -d "$path" ]] || PILOT_LIBS+=("$path")
done
if [[ ${#PILOT_LIBS[@]} -gt 0 ]]; then
  PILOT_JOINED="$(IFS=:; echo "${PILOT_LIBS[*]}")"
  export LD_LIBRARY_PATH="$PILOT_JOINED:${LD_LIBRARY_PATH:-}"
fi
export CUQUANTUM_SDK="$PILOT_SITE/cuquantum"
exec "$PILOT_PY" -B "$PILOT_DIR/M2_Pilot.py" suite "$@"

#!/usr/bin/env bash
set -euo pipefail
EVALUATE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVALUATE_OUT="$EVALUATE_DIR/evaluation_outputs"
EVALUATE_PY="${NAKDONG_PYTHON:-$(command -v python3)}"
EVALUATE_MODE="${1:-run}"
[[ -x "$EVALUATE_PY" ]] || { echo "Validated WSL Python missing" >&2; exit 31; }
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$EVALUATE_OUT/cache"
export CUDA_CACHE_PATH="$EVALUATE_OUT/cache/cuda"
export TMPDIR="$EVALUATE_OUT/tmp"
export MPLCONFIGDIR="$EVALUATE_OUT/cache/matplotlib"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
EVALUATE_SITE="$($EVALUATE_PY -B -c 'import site; print(site.getsitepackages()[0])')"
EVALUATE_LIBS=()
for path in "$EVALUATE_SITE"/nvidia/*/lib "$EVALUATE_SITE"/cuquantum/lib; do
  [[ ! -d "$path" ]] || EVALUATE_LIBS+=("$path")
done
if [[ ${#EVALUATE_LIBS[@]} -gt 0 ]]; then
  EVALUATE_JOINED="$(IFS=:; echo "${EVALUATE_LIBS[*]}")"
  export LD_LIBRARY_PATH="$EVALUATE_JOINED:${LD_LIBRARY_PATH:-}"
fi
export CUQUANTUM_SDK="$EVALUATE_SITE/cuquantum"
case "$EVALUATE_MODE" in
  dependencies) exec "$EVALUATE_PY" -B -m pip install --disable-pip-version-check --no-compile --target "$EVALUATE_OUT/vendor" --cache-dir "$EVALUATE_OUT/cache/pip" openpyxl==3.1.5 et_xmlfile==2.0.0 ;;
  checks) exec "$EVALUATE_PY" -B "$EVALUATE_DIR/M2_Evaluate_Checks.py" ;;
  audit) exec "$EVALUATE_PY" -B "$EVALUATE_DIR/M2_Evaluate_Audit.py" ;;
  check|authorize|run) exec "$EVALUATE_PY" -B "$EVALUATE_DIR/M2_Evaluate.py" "$EVALUATE_MODE" ;;
  *) echo "Unknown mode: $EVALUATE_MODE" >&2; exit 32 ;;
esac

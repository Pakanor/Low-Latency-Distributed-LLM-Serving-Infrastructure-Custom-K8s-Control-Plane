#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-$ROOT/venv/bin/python}"
DATE_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT="$($PY - <<'PY'
import subprocess
try:
    print(subprocess.check_output(['git','rev-parse','--short','HEAD'], text=True).strip())
except Exception:
    print('nogit')
PY
)"
OUT_DIR="${1:-$ROOT/bench/results/${DATE_TAG}_${COMMIT}}"
mkdir -p "$OUT_DIR/plots"

echo "[bench] output: $OUT_DIR"
"$PY" bench/env_info.py "$OUT_DIR/env.json"
"$PY" -c "from bench.common import log_cpu_freqs; from pathlib import Path; log_cpu_freqs(Path('$OUT_DIR/cpu_freq.csv'),'before')"

# BENCH_QUICK mode: reduced requests, fewer reps, less warmup
if [[ "${BENCH_QUICK:-0}" == "1" ]]; then
  VAL_QUICK="--quick"
  export CORRECTNESS_QUICK=1
  echo "[bench] BENCH_QUICK=1: smoke mode enabled"
else
  VAL_QUICK=""
  export CORRECTNESS_QUICK="${CORRECTNESS_QUICK:-0}"
fi
if [[ "$CORRECTNESS_QUICK" == "1" ]]; then
  QUICK_ARGS="--quick"
else
  QUICK_ARGS=""
fi

# Krok 1: poprawność (pełny zestaw domyślnie; użyj CORRECTNESS_QUICK=1 dla szybkiego przebiegu)
if [[ "${SKIP_CORRECTNESS:-0}" != "1" ]]; then
  "$PY" bench/correctness.py --output "$OUT_DIR/correctness.json" $QUICK_ARGS
else
  echo "[bench] skipping correctness (SKIP_CORRECTNESS=1)"
fi

"$PY" -c "from bench.common import log_cpu_freqs; from pathlib import Path; log_cpu_freqs(Path('$OUT_DIR/cpu_freq.csv'),'after')"

# Krok 2: trace'y obciążenia (generowane deterministycznie; identyczne dla każdego wariantu)
if [[ "${SKIP_TRACES:-0}" != "1" ]]; then
  "$PY" bench/make_trace.py --out-dir "$ROOT/bench/traces" \
    --seed 42 --max-model-len 2048 --num-requests 300 \
    --input-grid 128,512,1536 --output-grid 128,512
  cp -r "$ROOT/bench/traces" "$OUT_DIR/traces"
else
  echo "[bench] skipping traces (SKIP_TRACES=1)"
fi

# Krok 3: walidacja wariantów (cross-variant correctness)
# Uruchamiana PO correctness.py, przed resztą benchmarków
if [[ "${SKIP_VALIDATION:-0}" != "1" ]]; then
  echo "[bench] Running cross-variant validation..."
  # "|| VAL_EXIT=$?": przy set -e sam błąd przerwałby skrypt przed obsługą poniżej
  VAL_EXIT=0
  "$PY" bench/validate_variants.py \
    --trace "$ROOT/bench/traces/const.jsonl" \
    --num-requests 8 \
    --output-dir "$OUT_DIR/validation" \
    $VAL_QUICK || VAL_EXIT=$?
  if [[ $VAL_EXIT -ne 0 ]]; then
    echo "[bench] VALIDATION FAILED (exit code $VAL_EXIT)"
    if [[ "${FAIL_ON_VALIDATION:-1}" == "1" ]]; then
      exit $VAL_EXIT
    fi
  else
    echo "[bench] Validation PASSED"
  fi
else
  echo "[bench] skipping validation (SKIP_VALIDATION=1)"
fi

echo "[bench] done -> $OUT_DIR"
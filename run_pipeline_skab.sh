#!/usr/bin/env bash
# run_pipeline_skab.sh
# Wait for all 20 synthetic SKAB classical models, then run Track B → C → stats → figures.
# Usage: bash run_pipeline_skab.sh [n_bootstrap]
set -euo pipefail

VENV="$(dirname "$0")/.venv/bin/activate"
MODELS_DIR="$(dirname "$0")/results/models"
TABLES_DIR="$(dirname "$0")/results/tables"
N_BOOTSTRAP="${1:-500}"

source "$VENV"
cd "$(dirname "$0")"

# ── 1. Wait for all 20 synthetic models ──────────────────────────────────────
DETECTORS=(IF LOF OCSVM ZScore ECOD)
WINDOWS=(5 10 30 60)

echo "[pipeline] Waiting for 20 synthetic models..."
while true; do
    n_ready=0
    for det in "${DETECTORS[@]}"; do
        for w in "${WINDOWS[@]}"; do
            f="$MODELS_DIR/synthetic_${det}_W${w}.pkl"
            [[ -f "$f" ]] && n_ready=$((n_ready+1))
        done
    done
    echo "[pipeline]   $n_ready/20 synthetic models ready ($(date '+%H:%M:%S'))"
    [[ $n_ready -ge 20 ]] && break
    sleep 60
done
echo "[pipeline] All 20 synthetic models ready."

# ── 2. Track B — SKAB zero-shot ──────────────────────────────────────────────
echo "[pipeline] Running Track B (SKAB)..."
python3 -m evaluation.track_b --dataset skab --all --n-bootstrap "$N_BOOTSTRAP" \
    > /tmp/track_b_skab.log 2>&1
echo "[pipeline] Track B done — $(grep -c 'F1_PAK' /tmp/track_b_skab.log || echo 0) rows logged."

# ── 3. Track C — SKAB few-shot ───────────────────────────────────────────────
echo "[pipeline] Running Track C (SKAB)..."
python3 -m evaluation.track_c --dataset skab --all --n-bootstrap "$N_BOOTSTRAP" \
    > /tmp/track_c_skab.log 2>&1
echo "[pipeline] Track C done."

# ── 4. Transfer gap analysis ─────────────────────────────────────────────────
echo "[pipeline] Computing transfer gap analysis..."
python3 -m evaluation.transfer_gap \
    "$TABLES_DIR/track_a_results.csv" \
    "$TABLES_DIR/track_b_results.csv" \
    --track_c "$TABLES_DIR/track_c_results.csv" \
    > /tmp/transfer_gap.log 2>&1
echo "[pipeline] Transfer gap done."

# ── 5. Statistical tests on Track A (SKAB) ───────────────────────────────────
echo "[pipeline] Running statistical tests..."
python3 -m evaluation.statistical_tests \
    "$TABLES_DIR/track_a_results.csv" \
    --control ECOD \
    > /tmp/stats_skab.log 2>&1
echo "[pipeline] Statistical tests done."

# ── 6. Generate figures and LaTeX tables ─────────────────────────────────────
echo "[pipeline] Generating figures and tables..."
python3 experiments/generate_results.py > /tmp/generate_results.log 2>&1
echo "[pipeline] Figures done. See results/figures/"

echo "[pipeline] SKAB pipeline complete at $(date)"

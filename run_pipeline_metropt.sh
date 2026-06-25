#!/usr/bin/env bash
# run_pipeline_metropt.sh
# Wait for MetroPT download, extract, train, then run Tracks A/B/C.
# Usage: bash run_pipeline_metropt.sh [n_bootstrap]
set -euo pipefail

VENV="$(dirname "$0")/.venv/bin/activate"
DATA_DIR="$(dirname "$0")/data/metropt"
MODELS_DIR="$(dirname "$0")/results/models"
TABLES_DIR="$(dirname "$0")/results/tables"
N_BOOTSTRAP="${1:-500}"
METROPT_ZIP_SIZE_MB=218

source "$VENV"
cd "$(dirname "$0")"

# ── 1. Wait for download to complete ─────────────────────────────────────────
echo "[metropt] Waiting for MetroPT download to complete (~${METROPT_ZIP_SIZE_MB}MB)..."
while true; do
    # Find the largest zip file in data/metropt (aria2c may rename to metropt3.2.zip)
    ZIP_FILE=$(ls -S "$DATA_DIR"/*.zip 2>/dev/null | head -1 || echo "")
    if [[ -z "$ZIP_FILE" ]]; then
        echo "[metropt]   No zip file found, waiting..."
        sleep 60
        continue
    fi
    SIZE_MB=$(du -m "$ZIP_FILE" | cut -f1)
    echo "[metropt]   $(basename "$ZIP_FILE"): ${SIZE_MB}MB / ~${METROPT_ZIP_SIZE_MB}MB ($(date '+%H:%M:%S'))"
    if [[ $SIZE_MB -ge $((METROPT_ZIP_SIZE_MB - 5)) ]]; then
        echo "[metropt] Download complete: $ZIP_FILE (${SIZE_MB}MB)"
        break
    fi
    sleep 120
done

# ── 2. Extract ZIP ────────────────────────────────────────────────────────────
echo "[metropt] Extracting $ZIP_FILE..."
python3 -c "
import zipfile, os, sys, shutil
from pathlib import Path

zip_path = sys.argv[1]
dest = Path(sys.argv[2])

with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()
    print(f'ZIP contents: {names}')
    csv_files = [n for n in names if n.lower().endswith('.csv')]
    print(f'CSV files: {csv_files}')
    if not csv_files:
        print('ERROR: no CSV files in zip', file=sys.stderr)
        sys.exit(1)
    # Extract the main CSV (largest one if multiple)
    csv_name = sorted(csv_files, key=lambda n: z.getinfo(n).file_size, reverse=True)[0]
    print(f'Extracting: {csv_name}')
    z.extract(csv_name, dest)
    extracted = dest / csv_name
    # Normalise name
    final = dest / 'MetroPT3.csv'
    if extracted != final:
        shutil.move(str(extracted), str(final))
        print(f'Renamed to MetroPT3.csv')
    print(f'Done: {final} ({final.stat().st_size / 1e6:.1f} MB)')
" "$ZIP_FILE" "$DATA_DIR"

echo "[metropt] Extraction complete."

# ── 3. Track A — MetroPT native evaluation ───────────────────────────────────
echo "[metropt] Running Track A (MetroPT)..."
python3 -m evaluation.track_a --dataset metropt --all --n-bootstrap "$N_BOOTSTRAP" \
    > /tmp/track_a_metropt.log 2>&1
echo "[metropt] Track A done."

# ── 4. Train Ensemble on MetroPT ─────────────────────────────────────────────
echo "[metropt] Training Ensemble on MetroPT..."
for W in 5 10 30 60; do
    python3 -m training.train_ensemble --dataset metropt --window-sec "$W" \
        >> /tmp/train_ensemble_metropt.log 2>&1 || true
done
echo "[metropt] Ensemble training done."

# ── 5. Synthetic training — 15-channel for MetroPT ───────────────────────────
echo "[metropt] Training 15-channel synthetic models for MetroPT..."
python3 -m training.train_synthetic --all --n-channels 15 --prefix synthetic_metropt \
    > /tmp/train_synthetic_metropt.log 2>&1
echo "[metropt] Synthetic MetroPT training done."

# ── 6. Track B — MetroPT zero-shot ───────────────────────────────────────────
echo "[metropt] Running Track B (MetroPT)..."
python3 -m evaluation.track_b --dataset metropt --all --n-bootstrap "$N_BOOTSTRAP" \
    > /tmp/track_b_metropt.log 2>&1
echo "[metropt] Track B done."

# ── 7. Track C — MetroPT few-shot ────────────────────────────────────────────
echo "[metropt] Running Track C (MetroPT)..."
python3 -m evaluation.track_c --dataset metropt --all --n-bootstrap "$N_BOOTSTRAP" \
    > /tmp/track_c_metropt.log 2>&1
echo "[metropt] Track C done."

# ── 8. Transfer gap analysis (combined SKAB + MetroPT) ───────────────────────
echo "[metropt] Re-running transfer gap analysis (all datasets)..."
python3 -m evaluation.transfer_gap \
    "$TABLES_DIR/track_a_results.csv" \
    "$TABLES_DIR/track_b_results.csv" \
    --track_c "$TABLES_DIR/track_c_results.csv" \
    > /tmp/transfer_gap_all.log 2>&1
echo "[metropt] Transfer gap done."

# ── 9. Statistical tests (all datasets combined) ─────────────────────────────
echo "[metropt] Re-running statistical tests (all datasets)..."
python3 -m evaluation.statistical_tests \
    "$TABLES_DIR/track_a_results.csv" \
    --control ECOD \
    > /tmp/stats_all.log 2>&1
echo "[metropt] Statistical tests done."

# ── 10. Regenerate all figures and tables ────────────────────────────────────
echo "[metropt] Regenerating figures and tables..."
python3 experiments/generate_results.py > /tmp/generate_results_all.log 2>&1
echo "[metropt] Figures done. See results/figures/"

echo "[metropt] MetroPT pipeline complete at $(date)"

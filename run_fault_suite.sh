#!/usr/bin/env bash
# run_fault_suite.sh — Run SKAB producer + fault injection suite.
# The 3-broker Kafka cluster (kafka-1/2/3) must already be running.
# Bootstrap servers: localhost:9094,9095,9096
#
# Usage:
#   bash run_fault_suite.sh [--no-dry-run] [--scenario S1] [--n-trials 20]
#
# Default: --dry-run (safe test). Pass --no-dry-run for real experiment.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/.venv/bin/activate"

DRY_RUN="--dry-run"
SCENARIO="all"
N_TRIALS=20

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-dry-run)  DRY_RUN=""; shift ;;
        --scenario)    SCENARIO="$2"; shift 2 ;;
        --n-trials)    N_TRIALS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

source "$VENV"
cd "$SCRIPT_DIR"

PRODUCER_PID=""

cleanup() {
    echo "[fault-suite] Cleaning up producer..."
    [[ -n "$PRODUCER_PID" ]] && kill "$PRODUCER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ── 1. Verify cluster health ──────────────────────────────────────────────────
echo "[fault-suite] Checking Kafka cluster health (localhost:9094,9095,9096)..."
python3 - <<'PYEOF'
import sys
sys.path.insert(0, ".")
from experiments.fault_suite import check_cluster_health
ok = check_cluster_health()
if not ok:
    print("ERROR: Kafka cluster not healthy!", file=sys.stderr)
    sys.exit(1)
print("Cluster healthy (3 brokers).")
PYEOF

# ── 2. Create topic ───────────────────────────────────────────────────────────
if [[ -z "$DRY_RUN" ]]; then
    echo "[fault-suite] Creating topic iiot-sensor-windows..."
    docker exec kafka-1 kafka-topics \
        --bootstrap-server kafka-1:9092 \
        --create --if-not-exists \
        --topic iiot-sensor-windows \
        --partitions 3 \
        --replication-factor 3 2>/dev/null || true
fi

# ── 3. Start producer ─────────────────────────────────────────────────────────
if [[ -z "$DRY_RUN" ]]; then
    echo "[fault-suite] Starting SKAB producer (500ms/window)..."
    python3 -m pipeline.kafka_producer \
        --bootstrap localhost:9094,localhost:9095,localhost:9096 \
        --window-sec 30 \
        --delay-ms 500 \
        > /tmp/kafka_producer.log 2>&1 &
    PRODUCER_PID=$!
    echo "[fault-suite] Producer PID=$PRODUCER_PID"
    sleep 6  # allow a few windows to accumulate before first fault
fi

# ── 4. Run fault injection suite ─────────────────────────────────────────────
echo "[fault-suite] Running fault suite (scenario=$SCENARIO, n_trials=$N_TRIALS, dry_run=${DRY_RUN:-false})..."
ARGS="--scenario $SCENARIO --n-trials $N_TRIALS"
[[ -n "$DRY_RUN" ]] && ARGS="$ARGS --dry-run"

python3 -m experiments.fault_suite $ARGS | tee /tmp/fault_suite.log

echo "[fault-suite] Done. Results at results/tables/fault_injection.csv"

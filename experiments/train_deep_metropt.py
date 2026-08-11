"""
train_deep_metropt.py — Phase 2A: Train deep models on MetroPT-3

Trains LSTM_AE, AnomalyTransformer, and TranAD on MetroPT-3 normal data.

Features:
  - Each model uses its own native fit() — no duplicated training loops
  - Job-level skip: completed jobs are recorded and skipped on re-run
  - Graceful interrupt: Ctrl+C finishes current job, stops before next one
  - GPU-aware with automatic fallback to CPU

Usage:
    # Train all deep models on MetroPT at all window sizes
    python experiments/train_deep_metropt.py --all

    # Train a specific model at one window size
    python experiments/train_deep_metropt.py --detector LSTM_AE --window-sec 30

    # Retrain (ignore completed-job cache)
    python experiments/train_deep_metropt.py --all --no-resume

    # Show status
    python experiments/train_deep_metropt.py --status

Output:
    results/models/metropt_{detector}_W{window}.pkl
    results/tables/deep_train_metropt.csv
    checkpoints/metropt_training_status.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import signal
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.config import (
    DEEP_DETECTORS, DEEP_EPOCHS, DEEP_BATCH_SIZE, DEEP_LR, DEEP_PATIENCE,
    MODELS_DIR, TABLES_DIR, WINDOW_SIZES,
)
from models.base import AnomalyDetector

STATUS_DIR = ROOT / "checkpoints"
STATUS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = TABLES_DIR / "deep_train_metropt.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_deep_metropt")

# ── Graceful interrupt ────────────────────────────────────────────────────────
_STOP_AFTER_CURRENT = False

def _signal_handler(signum, frame):
    global _STOP_AFTER_CURRENT
    if _STOP_AFTER_CURRENT:
        log.warning("Second interrupt — force-quitting.")
        sys.exit(1)
    _STOP_AFTER_CURRENT = True
    log.warning("Interrupt received. Current job will finish, then training stops.")
    log.warning("Press Ctrl+C again to force-quit immediately.")

signal.signal(signal.SIGINT, _signal_handler)


# ── Detector registry ─────────────────────────────────────────────────────────
_REGISTRY = {
    "LSTM_AE":            ("models.deep.lstm_ae",              "LSTMAutoencoder"),
    "AnomalyTransformer": ("models.deep.anomaly_transformer",  "AnomalyTransformerDetector"),
    "TranAD":             ("models.deep.tranad",               "TranADDetector"),
}

def _load_class(name: str):
    import importlib
    mod, cls = _REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)


# ── Status tracking ───────────────────────────────────────────────────────────
def _status_file() -> Path:
    return STATUS_DIR / "metropt_training_status.json"

def _load_status() -> dict:
    p = _status_file()
    return json.loads(p.read_text()) if p.exists() else {}

def _save_status(s: dict):
    _status_file().write_text(json.dumps(s, indent=2))

def _job_key(det: str, w: int) -> str:
    return f"{det}_W{w}"

def _model_file(det: str, w: int) -> Path:
    return MODELS_DIR / f"metropt_{det}_W{w}.pkl"

def _is_valid_model(det: str, w: int) -> bool:
    """True if the saved .pkl is a real trained model (not a tiny stub)."""
    p = _model_file(det, w)
    if not p.exists():
        return False
    # LSTM_AE writes a tiny pickle + a .pt sidecar. Check sidecar exists.
    if det == "LSTM_AE":
        pt = p.with_suffix(p.suffix + ".pt")
        return pt.exists() and pt.stat().st_size > 10_000
    # AT/TranAD write a single torch.save file; should be > 50 KB
    return p.stat().st_size > 50_000


# ── Data loading (cached per window size) ─────────────────────────────────────
_DATA_CACHE: dict = {}

def _get_data(window_sec: int):
    if window_sec in _DATA_CACHE:
        return _DATA_CACHE[window_sec]
    log.info("Loading MetroPT-3  W=%ds ...", window_sec)
    from data.metropt.loader import load_metropt_for_training
    data = load_metropt_for_training(window_sec=window_sec)
    X_tr, X_val, X_te, y_te = data
    log.info("  train=%d  val=%d  test=%d  anom=%.1f%%",
             len(X_tr), len(X_val), len(X_te), 100 * y_te.mean())
    _DATA_CACHE[window_sec] = data
    return data


# ── Results CSV ───────────────────────────────────────────────────────────────
_CSV_COLS = ["timestamp", "dataset", "detector", "window_sec",
             "n_train", "n_val", "n_test",
             "test_f1", "test_precision", "test_recall",
             "elapsed_s", "model_path"]

def _append_results(det, w, n_tr, n_val, n_te, f1, prec, rec, elapsed, path):
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    need_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLS, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        writer.writerow({
            "timestamp": ts, "dataset": "metropt",
            "detector": det, "window_sec": w,
            "n_train": n_tr, "n_val": n_val, "n_test": n_te,
            "test_f1": round(f1, 6), "test_precision": round(prec, 6),
            "test_recall": round(rec, 6),
            "elapsed_s": round(elapsed, 1), "model_path": str(path),
        })


# ── Single job training ───────────────────────────────────────────────────────
def train_one(
    detector_name: str,
    window_sec: int,
    epochs: int = DEEP_EPOCHS,
    batch_size: int = DEEP_BATCH_SIZE,
    lr: float = DEEP_LR,
    patience: int = DEEP_PATIENCE,
    resume: bool = True,
) -> Path | None:
    """Train one (detector, window) combination using the model's native fit()."""
    key = _job_key(detector_name, window_sec)
    status = _load_status()
    out_path = _model_file(detector_name, window_sec)

    # Skip if already complete
    if resume and key in status and status[key].get("completed"):
        if _is_valid_model(detector_name, window_sec):
            log.info("[SKIP] %-25s W=%2ds  — already done (F1=%.4f)",
                     detector_name, window_sec, status[key].get("f1", 0))
            return out_path
        else:
            log.warning("[REDO] %s — status says done but model file is missing/corrupt", key)

    log.info("─" * 60)
    log.info("Job: %-25s  W=%2ds  epochs=%d  lr=%s",
             detector_name, window_sec, epochs, lr)
    log.info("─" * 60)

    X_tr, X_val, X_te, y_te = _get_data(window_sec)

    # Instantiate with correct kwargs per model type
    det_cls = _load_class(detector_name)
    if detector_name == "LSTM_AE":
        det = det_cls(epochs=epochs, lr=lr, batch_size=batch_size, patience=patience)
    else:  # AnomalyTransformer and TranAD use 'batch' not 'batch_size'
        det = det_cls(epochs=epochs, lr=lr, batch=batch_size, patience=patience)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s | training on %d normal windows", dev, len(X_tr))

    t0 = time.time()
    try:
        det.fit(X_tr)
    except KeyboardInterrupt:
        log.warning("Interrupted mid-fit — %s not saved.", key)
        global _STOP_AFTER_CURRENT
        _STOP_AFTER_CURRENT = True
        return None

    elapsed = time.time() - t0
    log.info("fit() done in %.1fs", elapsed)

    # Evaluate
    log.info("Evaluating on %d test windows ...", len(X_te))
    y_pred = det.predict(X_te)
    f1   = f1_score(y_te, y_pred, zero_division=0)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred, zero_division=0)
    log.info("  F1=%.4f  Prec=%.4f  Rec=%.4f", f1, prec, rec)

    # Save
    det.save(out_path)
    log.info("Model saved → %s", out_path)

    # Record
    _append_results(detector_name, window_sec,
                    len(X_tr), len(X_val), len(X_te),
                    f1, prec, rec, elapsed, out_path)

    status[key] = {
        "completed": True,
        "f1": round(f1, 4),
        "elapsed_s": round(elapsed, 1),
        "finished": datetime.now().isoformat(),
    }
    _save_status(status)
    return out_path


# ── Status display ────────────────────────────────────────────────────────────
def print_status():
    status = _load_status()
    print(f"\n{'='*62}")
    print("  MetroPT Deep Model Training Status")
    print(f"{'='*62}")
    for det in DEEP_DETECTORS:
        for w in WINDOW_SIZES:
            key = _job_key(det, w)
            info = status.get(key, {})
            valid = _is_valid_model(det, w)
            if info.get("completed") and valid:
                sym, detail = "✅", f"F1={info.get('f1','?')}  t={info.get('elapsed_s','?')}s"
            elif info.get("completed") and not valid:
                sym, detail = "⚠️ ", "status=done but model file missing/corrupt"
            elif valid:
                sym, detail = "📦", "model file exists (external training)"
            else:
                sym, detail = "⬜", "not started"
            print(f"  {sym} {det:25s} W={w:2d}s  {detail}")
    print(f"{'='*62}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Train deep models on MetroPT-3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--all", action="store_true",
                        help="Train all detectors × all window sizes")
    parser.add_argument("--detector", choices=list(_REGISTRY),
                        help="Train a specific detector")
    parser.add_argument("--window-sec", type=int, choices=WINDOW_SIZES,
                        help="Train at a specific window size only")
    parser.add_argument("--epochs",    type=int,   default=DEEP_EPOCHS)
    parser.add_argument("--batch",     type=int,   default=DEEP_BATCH_SIZE)
    parser.add_argument("--lr",        type=float, default=DEEP_LR)
    parser.add_argument("--patience",  type=int,   default=DEEP_PATIENCE)
    parser.add_argument("--resume",    action="store_true", default=True,
                        help="Skip already-completed jobs (default)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore completed-job cache and retrain everything")
    parser.add_argument("--status",    action="store_true",
                        help="Print status and exit")
    args = parser.parse_args()

    if args.status:
        print_status()
        return

    resume = not args.no_resume

    if args.all:
        detectors = list(_REGISTRY)
        windows   = WINDOW_SIZES
    elif args.detector:
        detectors = [args.detector]
        windows   = [args.window_sec] if args.window_sec else WINDOW_SIZES
    else:
        parser.print_help()
        print("\n  ERROR: specify --all or --detector")
        sys.exit(1)

    total = len(detectors) * len(windows)
    print(f"\n{'='*62}")
    print(f"  MetroPT-3 Deep Model Training  [{total} jobs]")
    print(f"  epochs={args.epochs}  batch={args.batch}  lr={args.lr}")
    print(f"  resume={resume}")
    print(f"{'='*62}\n")

    done = 0
    for det in detectors:
        for w in windows:
            if _STOP_AFTER_CURRENT:
                log.warning("Stopping before next job (interrupt received earlier).")
                break
            train_one(
                det, w,
                epochs=args.epochs,
                batch_size=args.batch,
                lr=args.lr,
                patience=args.patience,
                resume=resume,
            )
            done += 1
            log.info("Progress: %d/%d jobs complete", done, total)
        if _STOP_AFTER_CURRENT:
            break

    print_status()


if __name__ == "__main__":
    main()

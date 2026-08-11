# Kafka IIoT Anomaly Detection — Journal Version

A paper based on this repository is currently being written for submission to
IEEE Internet of Things Journal. Results, figures, and the manuscript itself
are being actively revised and should be treated as work in progress, not a
final, citable record.

Extends the conference paper with:
- **11 detectors** across 4 tiers: Classical (IF, LOF, OCSVM, Z-Score, ECOD), Online (HST, RRCF), Deep (LSTM-AE, Anomaly Transformer, TranAD), Ensemble
- **Two datasets**: SKAB (water circulation testbed, 8 channels) + MetroPT-3 (metro-train air compressor, 15 channels)
- **Three evaluation tracks**: A (native), B (zero-shot transfer), C (few-shot adaptation)
- **Three F1 protocols**: window-level, point-adjust (PA), strict PA%K
- **60 fault injection trials** (N=20 each) across 3 broker failure scenarios
- **Optuna hyperparameter optimization** per detector per dataset
- End-to-end validated Kafka pipeline (3-broker KRaft, replication factor 3)

## What is in this repository

This repository tracks source code only. The following are intentionally
excluded from version control and must be regenerated locally (see Quick
Start below):
- **Trained model weights** (`results/models/`, `checkpoints/`) — regenerate with `make train`
- **Raw datasets** (`data/skab/data/`, `data/metropt/*.csv`, etc.) — see `make data` for download instructions
- **Result tables and figures** (`results/tables/`, `results/figures/`) — regenerate with `make results`
- **The paper itself** (`paper/`) — drafted and versioned separately from this code repository. `paper/main.tex` and `paper/refs.bib` were tracked in earlier commits by mistake and have since been removed from version control; the manuscript source lives outside this repo.

## Structure

```
pipeline/       Kafka producer, aggregator, feature extractor, inference engine
models/         All 11 detector implementations
training/       Optuna HP search + deep learning training loop
evaluation/     Track A/B/C, transfer gap, statistical tests
experiments/    Fault injection suite, window sweep, result generation
data/           Dataset loaders (SKAB, MetroPT-3, synthetic) — raw data not tracked
paper/          IEEEtran journal format LaTeX — not tracked, drafted separately
results/        Auto-generated tables, figures, and model weights — not tracked
tests/          Unit + integration test suite
docker/         3-broker KRaft cluster + tc-netem network partition scripts
```

## Quick Start

```bash
make data      # prepare datasets
make train     # Optuna HP search + deep learning training
make eval      # run all evaluation tracks
make fault     # N=20 fault injection trials
make results   # generate all tables and figures
make paper     # compile LaTeX
```

## Key References

- Xu et al., *Anomaly Transformer*, ICLR 2022
- Tuli et al., *TranAD*, VLDB 2022
- Li et al., *ECOD*, IEEE TKDE 2022
- Katser & Kozitsin, *SKAB*, Kaggle 2020

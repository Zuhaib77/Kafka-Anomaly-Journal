# Kafka IIoT Anomaly Detection — Journal Version

IEEE Internet of Things Journal submission.

Extends the conference paper with:
- **12 detectors** across 4 tiers: Classical (IF, LOF, OCSVM, Z-Score, ECOD), Online (HST, RRCF), Deep (LSTM-AE, TCN-AE, Anomaly Transformer, TranAD), Ensemble
- **Two datasets**: SKAB (water pump, 8 channels) + Pump Sensor (Kaggle, 52 channels)
- **Three evaluation tracks**: A (native), B (zero-shot transfer), C (few-shot adaptation)
- **Three F1 protocols**: window-level, point-adjust (PA), strict PA%K
- **N=20 fault injection trials** across 3 broker failure scenarios
- **Optuna hyperparameter optimization** per detector per dataset
- End-to-end validated Kafka pipeline (3-broker KRaft, replication factor 3)

## Structure

```
pipeline/       Kafka producer, aggregator, feature extractor, inference engine
models/         All 12 detector implementations
training/       Optuna HP search + deep learning training loop
evaluation/     Track A/B/C, transfer gap, statistical tests
experiments/    Fault injection suite, window sweep, result generation
data/           Dataset loaders (SKAB, Pump Sensor, Synthetic)
paper/          IEEEtran journal format LaTeX
results/        Auto-generated tables and figures (never hand-edited)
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

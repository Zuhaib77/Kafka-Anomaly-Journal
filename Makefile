PYTHON       := python3
WINDOW_SIZES := 5 10 30 60
DATASETS     := skab pump

CLASSICAL_DETECTORS := IF LOF OCSVM ZScore ECOD
ONLINE_DETECTORS    := HST RRCF
DEEP_DETECTORS      := LSTM_AE AnomalyTransformer TranAD

RESULTS_DIR := results
TABLES_DIR  := $(RESULTS_DIR)/tables
FIGURES_DIR := $(RESULTS_DIR)/figures
MODELS_DIR  := $(RESULTS_DIR)/models

.PHONY: all install data train-classical train-deep train \
        eval transfer-gap stats fault results paper test clean

# ── Default target ────────────────────────────────────────────────────────────
all: install train eval transfer-gap stats results paper

# ── Environment ───────────────────────────────────────────────────────────────
install:
	$(PYTHON) -m pip install -r requirements.txt

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	@echo ""
	@echo "==== Download instructions ===="
	@echo ""
	@echo "SKAB (Skoltech Anomaly Benchmark):"
	@echo "  git clone https://github.com/waico/SKAB.git data/skab"
	@echo "  -- or --"
	@echo "  kaggle datasets download -d yuriykatser/skoltech-anomaly-benchmark-skab -p data/skab --unzip"
	@echo ""
	@echo "Pump Sensor Dataset:"
	@echo "  kaggle datasets download -d nphantawee/pump-sensor-data -p data/pump_sensor --unzip"
	@echo "  -- or --"
	@echo "  Direct download: https://www.kaggle.com/datasets/nphantawee/pump-sensor-data"
	@echo ""
	@echo "Place files so that:"
	@echo "  data/skab/       contains alldata_skab.csv (and per-experiment CSVs)"
	@echo "  data/pump_sensor/ contains sensor.csv"
	@echo ""

# ── Training — classical detectors ───────────────────────────────────────────
train-classical:
	$(foreach DS,$(DATASETS), \
	  $(foreach DET,$(CLASSICAL_DETECTORS) $(ONLINE_DETECTORS), \
	    $(foreach W,$(WINDOW_SIZES), \
	      $(PYTHON) -m training.train_classical \
	        --dataset $(DS) --detector $(DET) --window-sec $(W) ; \
	    ) \
	  ) \
	)

# ── Training — deep detectors ─────────────────────────────────────────────────
train-deep:
	$(foreach DS,$(DATASETS), \
	  $(foreach DET,$(DEEP_DETECTORS), \
	    $(foreach W,$(WINDOW_SIZES), \
	      $(PYTHON) -m training.train_deep \
	        --dataset $(DS) --detector $(DET) --window-sec $(W) ; \
	    ) \
	  ) \
	)

# ── Training — all ────────────────────────────────────────────────────────────
train: train-classical train-deep

# ── Evaluation — three tracks ─────────────────────────────────────────────────
eval:
	$(PYTHON) -m evaluation.track_a --all
	$(PYTHON) -m evaluation.track_b --all
	$(PYTHON) -m evaluation.track_c --all

# ── Transfer-gap analysis ─────────────────────────────────────────────────────
transfer-gap:
	$(PYTHON) -m evaluation.transfer_gap

# ── Statistical significance tests ───────────────────────────────────────────
stats:
	$(PYTHON) -m evaluation.statistical_tests

# ── Fault-injection experiment suite ─────────────────────────────────────────
fault:
	$(PYTHON) -m experiments.fault_suite --scenario all --n-trials 20

# ── Generate results tables and figures ──────────────────────────────────────
results:
	$(PYTHON) -m experiments.generate_results

# ── Compile paper ─────────────────────────────────────────────────────────────
paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex
	cd paper && bibtex main
	cd paper && pdflatex -interaction=nonstopmode main.tex
	cd paper && pdflatex -interaction=nonstopmode main.tex

# ── Tests ─────────────────────────────────────────────────────────────────────
test:
	$(PYTHON) -m pytest tests/ -v

# ── Clean generated artefacts ────────────────────────────────────────────────
clean:
	rm -f $(TABLES_DIR)/*.csv
	rm -f $(FIGURES_DIR)/*.pdf
	rm -f $(MODELS_DIR)/*.pkl

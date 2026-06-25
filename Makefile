PYTHON       := python3
WINDOW_SIZES := 5 10 30 60
DATASETS     := skab metropt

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
	@echo "MetroPT-3 (Metro Train Air Compressor, UCI ML Repository #791):"
	@echo "  wget -P data/metropt https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
	@echo "  cd data/metropt && unzip metropt+3+dataset.zip && mv 'MetroPT3(AirCompressor).csv' MetroPT3.csv"
	@echo "  -- DOI: 10.24432/C5PG6T  (Veloso et al., Scientific Data 2022)"
	@echo ""
	@echo "Place files so that:"
	@echo "  data/skab/    contains fault CSVs (valve1/, valve2/, other/)"
	@echo "  data/metropt/ contains MetroPT3.csv (or MetroPT3(AirCompressor).csv)"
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
	$(PYTHON) -m evaluation.track_a --dataset skab --all
	$(PYTHON) -m evaluation.track_a --dataset metropt --all
	$(PYTHON) -m evaluation.track_b --dataset skab --all
	$(PYTHON) -m evaluation.track_b --dataset metropt --all
	$(PYTHON) -m evaluation.track_c --dataset skab --all
	$(PYTHON) -m evaluation.track_c --dataset metropt --all

# ── Transfer-gap analysis ─────────────────────────────────────────────────────
transfer-gap:
	$(PYTHON) -m evaluation.transfer_gap \
	    $(TABLES_DIR)/track_a_results.csv \
	    $(TABLES_DIR)/track_b_results.csv \
	    --track_c $(TABLES_DIR)/track_c_results.csv

# ── Statistical significance tests ───────────────────────────────────────────
stats:
	$(PYTHON) -m evaluation.statistical_tests \
	    $(TABLES_DIR)/track_a_results.csv \
	    --control ECOD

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

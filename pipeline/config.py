"""Central configuration — single source of truth for all pipeline components."""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATA_DIR    = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR  = ROOT / "results" / "models"

SKAB_DIR        = DATA_DIR / "skab"
PUMP_DIR        = DATA_DIR / "pump_sensor"
SYNTHETIC_DIR   = DATA_DIR / "synthetic"

for d in [TABLES_DIR, FIGURES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Kafka ──────────────────────────────────────────────────────────────────
KAFKA_BROKERS       = "localhost:9092,localhost:9093,localhost:9094"
TOPIC_SKAB_RAW      = "skab.sensor.raw"
TOPIC_PUMP_RAW      = "pump.sensor.raw"
TOPIC_WINDOWS       = "sensor.windows"
TOPIC_ANOMALIES     = "sensor.anomalies"

# ── Windowing ─────────────────────────────────────────────────────────────
WINDOW_SIZES        = [5, 10, 30, 60]   # seconds
DEFAULT_WINDOW_SEC  = 30                 # primary window for paper tables

# SKAB: 1 Hz → rows per window = window_sec × 1
# Pump: 1/60 Hz → rows per window = window_sec / 60 (fractional; use ≥1)
SKAB_HZ     = 1.0
PUMP_HZ     = 1 / 60.0   # 1-minute intervals

# ── Feature extraction ────────────────────────────────────────────────────
STAT_NAMES = [
    "mean", "std", "min", "max", "median", "iqr",
    "skewness", "kurtosis", "autocorr_lag1",
    "dom_fft_freq", "rms",
]
N_STATS = len(STAT_NAMES)   # 11

# SKAB sensor columns (8 channels)
SKAB_CHANNELS = [
    "Accelerometer1RMS", "Accelerometer2RMS",
    "Current", "Pressure",
    "Temperature", "Thermocouple",
    "Voltage", "Volume Flow RateRMS",
]

# Pump sensor: 52 raw columns → filtered at load time to drop near-constant ones
PUMP_STATUS_COL   = "machine_status"
PUMP_NORMAL_LABEL = "NORMAL"
PUMP_FAULT_LABEL  = "BROKEN"

# ── Detectors ────────────────────────────────────────────────────────────
CLASSICAL_DETECTORS = ["IF", "LOF", "OCSVM", "ZScore", "ECOD"]
ONLINE_DETECTORS    = ["HST", "RRCF"]
DEEP_DETECTORS      = ["LSTM_AE", "AnomalyTransformer", "TranAD"]
ALL_DETECTORS       = CLASSICAL_DETECTORS + ONLINE_DETECTORS + DEEP_DETECTORS + ["Ensemble"]

# ── Training ─────────────────────────────────────────────────────────────
OPTUNA_TRIALS   = 50
CV_FOLDS        = 5
RANDOM_SEED     = 42

# Deep learning
DEEP_EPOCHS         = 50
DEEP_BATCH_SIZE     = 64
DEEP_LR             = 1e-3
DEEP_PATIENCE       = 10        # early stopping
DEEP_HIDDEN_DIM     = 64
DEEP_N_LAYERS       = 2
ANOMALY_T_D_MODEL   = 64        # Anomaly Transformer d_model
ANOMALY_T_HEADS     = 4
ANOMALY_T_N_LAYERS  = 3
ANOMALY_T_LAMBDA    = 3.0       # association discrepancy weight

# ── Evaluation ──────────────────────────────────────────────────────────
# Point-Adjust PA%K: fraction of anomaly segment that must be detected
PA_K = 0.10   # 10% — strict but fair

# Few-shot Track C
TRACK_C_NORMAL_WINDOWS = 10     # normal windows from target domain for threshold adaptation

# ── Fault injection ──────────────────────────────────────────────────────
FAULT_N_TRIALS     = 20         # trials per scenario
FAULT_SCENARIOS    = ["S1_follower_kill", "S2_controller_kill", "S3_network_partition"]
FAULT_NETEM_DELAY  = "200ms"
FAULT_NETEM_LOSS   = "5%"

# ── Plotting ────────────────────────────────────────────────────────────
PALETTE = {
    "IF":                   "#1565C0",   # blue
    "LOF":                  "#2E7D32",   # green
    "OCSVM":                "#E65100",   # deep orange
    "ZScore":               "#7B1FA2",   # purple
    "ECOD":                 "#00838F",   # teal
    "HST":                  "#4E342E",   # brown
    "RRCF":                 "#546E7A",   # blue-grey
    "LSTM_AE":              "#F9A825",   # amber
    "AnomalyTransformer":   "#C62828",   # red
    "TranAD":               "#AD1457",   # pink
    "Ensemble":             "#212121",   # near-black
}

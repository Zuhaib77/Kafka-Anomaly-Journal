"""
kafka_producer.py — SKAB sensor data producer for fault injection experiments.

Streams SKAB sliding windows to the Kafka topic `iiot-sensor-windows` in a
continuous loop.  Each message carries the window's sensor statistics as a
JSON-serialised dict.  Designed to run alongside experiments/fault_suite.py.

Usage
-----
    python -m pipeline.kafka_producer [--bootstrap localhost:9092,... ]
                                       [--window-sec 30]
                                       [--delay-ms 500]
                                       [--loop]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from pipeline.config import (
    KAFKA_BROKERS,
    SKAB_DIR,
    SKAB_CHANNELS,
    TOPIC_FAULT_WINDOWS,
    WINDOW_SIZES,
    DEFAULT_WINDOW_SEC,
)
from pipeline.features import extract_window

log = logging.getLogger(__name__)

TOPIC = TOPIC_FAULT_WINDOWS


_SKAB_CANDIDATE_ROOTS = [
    Path("/home/zuhaib/Projects_files/DRDO/Kafka_IIOT_Anomaly/kafka-anomaly/data/skab/data"),
    SKAB_DIR / "data",
    SKAB_DIR,
]


def _load_skab_files() -> list[pd.DataFrame]:
    """Return a list of raw SKAB sensor DataFrames from fault and normal files."""
    data_dir = None
    for candidate in _SKAB_CANDIDATE_ROOTS:
        if candidate.exists() and any(candidate.glob("**/*.csv")):
            data_dir = candidate
            break
    if data_dir is None:
        raise RuntimeError(f"No SKAB CSV data found in any of: {_SKAB_CANDIDATE_ROOTS}")

    dfs = []
    for csv_path in sorted(data_dir.glob("**/*.csv")):
        try:
            df = pd.read_csv(csv_path, sep=";", index_col="datetime", parse_dates=True)
            df = df[[c for c in SKAB_CHANNELS if c in df.columns]]
            if len(df) > 0:
                dfs.append(df)
        except Exception as exc:
            log.warning("Skipping %s: %s", csv_path, exc)
    if not dfs:
        raise RuntimeError(f"No valid SKAB CSVs found under {data_dir}")
    log.info("Loaded %d SKAB files (%d total rows) from %s",
             len(dfs), sum(len(d) for d in dfs), data_dir)
    return dfs


def _window_generator(
    dfs: list[pd.DataFrame],
    window_rows: int,
    stride: int = 1,
):
    """Yield (DataFrame window, file_idx, window_idx) in sequential order."""
    for file_idx, df in enumerate(dfs):
        n = len(df)
        if n < window_rows:
            continue
        for start in range(0, n - window_rows + 1, stride):
            yield df.iloc[start : start + window_rows], file_idx, start // stride


def run_producer(
    bootstrap_servers: str = KAFKA_BROKERS,
    window_sec: int = DEFAULT_WINDOW_SEC,
    delay_ms: float = 500.0,
    loop: bool = True,
    max_messages: int | None = None,
) -> None:
    """Produce SKAB windows to Kafka indefinitely (or until max_messages)."""
    try:
        from confluent_kafka import Producer, KafkaException
    except ImportError:
        raise ImportError("confluent_kafka is required: pip install confluent-kafka")

    producer = Producer({
        "bootstrap.servers": bootstrap_servers,
        "acks": "all",
        "retries": 5,
        "retry.backoff.ms": 200,
        "linger.ms": 5,
    })

    log.info("Connecting to Kafka at %s  topic=%s", bootstrap_servers, TOPIC)

    dfs = _load_skab_files()
    stride = max(1, window_sec // 2)  # 50% overlap

    sent = 0
    epoch = 0

    while True:
        epoch += 1
        log.info("Starting epoch %d over %d SKAB files", epoch, len(dfs))

        for window_df, file_idx, win_idx in _window_generator(dfs, window_sec, stride=stride):
            feats = extract_window(window_df, SKAB_CHANNELS)
            msg = {
                "file_idx":   file_idx,
                "window_idx": win_idx,
                "window_sec": window_sec,
                "features":   feats.tolist(),
                "produced_at": time.time(),
            }
            try:
                producer.produce(
                    TOPIC,
                    value=json.dumps(msg).encode(),
                    callback=_delivery_callback,
                )
                producer.poll(0)  # serve delivery callbacks without blocking
            except Exception as exc:
                log.warning("Produce error (will retry): %s", exc)
                time.sleep(1.0)
                continue

            sent += 1
            if sent % 100 == 0:
                log.info("Produced %d windows so far", sent)

            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)

            if max_messages is not None and sent >= max_messages:
                log.info("Reached max_messages=%d, stopping.", max_messages)
                producer.flush(timeout=10)
                return

        if not loop:
            break

    producer.flush(timeout=10)
    log.info("Producer finished. Total windows produced: %d", sent)


def _delivery_callback(err, msg) -> None:
    if err:
        log.warning("Delivery failed for topic=%s partition=%d: %s",
                    msg.topic(), msg.partition(), err)


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="SKAB sensor data Kafka producer.")
    p.add_argument("--bootstrap", default=KAFKA_BROKERS, dest="bootstrap",
                   help="Bootstrap servers (default from config)")
    p.add_argument("--window-sec", type=int, default=DEFAULT_WINDOW_SEC, dest="window_sec")
    p.add_argument("--delay-ms", type=float, default=500.0, dest="delay_ms",
                   help="Delay between messages in milliseconds (default 500)")
    p.add_argument("--no-loop", action="store_true", dest="no_loop",
                   help="Produce each file once then stop")
    p.add_argument("--max-messages", type=int, default=None, dest="max_messages",
                   help="Stop after producing this many messages")
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    args = _parse_args()
    run_producer(
        bootstrap_servers=args.bootstrap,
        window_sec=args.window_sec,
        delay_ms=args.delay_ms,
        loop=not args.no_loop,
        max_messages=args.max_messages,
    )

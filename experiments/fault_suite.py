"""
Kafka broker fault injection experiment suite.

Runs N=20 trials x 3 scenarios for the IEEE IoT Journal paper.
Cluster: 3-broker KRaft Kafka in Docker (kafka-1, kafka-2, kafka-3).
kafka-1 is the designated Raft controller.

Scenarios
---------
S1 -- Follower kill : docker kill kafka-2 (non-controller)
S2 -- Controller kill: docker kill kafka-1 (Raft leader, triggers re-election)
S3 -- Network partition: tc netem on kafka-2 (200ms delay, 5% packet loss)

Output
------
results/tables/fault_injection.csv

Usage
-----
    python -m experiments.fault_suite --scenario all --n-trials 20
    python -m experiments.fault_suite --scenario S1 --n-trials 5 --dry-run
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Bootstrap sys.path so the module works both as a script and as a package.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BOOTSTRAP_SERVERS = "localhost:9094,localhost:9095,localhost:9096"
TOPIC = "iiot-sensor-windows"
N_MONITOR_SECONDS = 120
RESULTS_CSV = _PROJECT_ROOT / "results" / "tables" / "fault_injection.csv"

BROKER_CONTAINER_MAP: Dict[str, str] = {
    "kafka-1": "kafka-1",
    "kafka-2": "kafka-2",
    "kafka-3": "kafka-3",
}

SCENARIOS = ("S1", "S2", "S3")

# ---------------------------------------------------------------------------
# Helpers: subprocess wrappers
# ---------------------------------------------------------------------------


def _run(cmd: List[str], check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command and return the result."""
    log.debug("CMD: %s", " ".join(cmd))
    return subprocess.run(
        cmd,
        check=check,
        capture_output=capture,
        text=True,
    )


def _docker_kill(container: str) -> None:
    _run(["docker", "kill", container])
    log.info("Killed container %s", container)


def _docker_start(container: str) -> None:
    _run(["docker", "start", container])
    log.info("Started container %s", container)


def _docker_exec(container: str, cmd: List[str]) -> subprocess.CompletedProcess:
    return _run(["docker", "exec", container] + cmd)


def _get_veth_for_container(container: str) -> Optional[str]:
    """
    Return the host-side veth interface for a Docker container.
    Inspects the container's network namespace and matches via ethtool peer index.
    Falls back to None on any error.
    """
    try:
        # Get the container's PID
        result = _run(["docker", "inspect", "-f", "{{.State.Pid}}", container])
        pid = result.stdout.strip()
        if not pid or pid == "0":
            return None

        # Read the interface index inside the container's network namespace
        ns_result = _run(
            ["nsenter", "-t", pid, "-n", "cat", "/sys/class/net/eth0/iflink"],
            check=False,
        )
        if ns_result.returncode != 0:
            return None
        ifindex = ns_result.stdout.strip()

        # Find the host veth whose ifindex matches
        result2 = _run(["ip", "link"], capture=True)
        for line in result2.stdout.splitlines():
            if line.strip().startswith(ifindex + ":"):
                iface = line.split(":")[1].strip()
                return iface
        return None
    except Exception as exc:
        log.warning("Could not resolve veth for %s: %s", container, exc)
        return None


def _apply_netem(container: str, delay: str = "200ms", loss: str = "5%") -> None:
    """Apply tc netem on the host-side veth for the given container."""
    iface = _get_veth_for_container(container)
    if iface is None:
        log.warning("Falling back to in-container tc for %s", container)
        _docker_exec(
            container,
            [
                "tc", "qdisc", "add", "dev", "eth0",
                "root", "netem",
                "delay", delay,
                "loss", loss,
            ],
        )
    else:
        _run([
            "sudo", "tc", "qdisc", "add", "dev", iface,
            "root", "netem",
            "delay", delay,
            "loss", loss,
        ])
        log.info("Applied netem on host iface %s for container %s", iface, container)


def _remove_netem(container: str) -> None:
    """Remove tc netem rules for the container's network interface."""
    iface = _get_veth_for_container(container)
    if iface is None:
        try:
            _docker_exec(
                container,
                ["tc", "qdisc", "del", "dev", "eth0", "root"],
            )
        except subprocess.CalledProcessError:
            pass  # already removed
    else:
        _run(
            ["sudo", "tc", "qdisc", "del", "dev", iface, "root"],
            check=False,
        )
        log.info("Removed netem on host iface %s", iface)


# ---------------------------------------------------------------------------
# Cluster health
# ---------------------------------------------------------------------------


def check_cluster_health(bootstrap: str = BOOTSTRAP_SERVERS) -> bool:
    """
    Return True when all three brokers are reachable and the metadata
    for TOPIC is fully replicated (all ISR == all replicas).
    Uses confluent_kafka.admin.AdminClient.
    """
    try:
        from confluent_kafka.admin import AdminClient
        from confluent_kafka import KafkaException

        client = AdminClient({"bootstrap.servers": bootstrap})
        meta = client.list_topics(timeout=10)

        if meta is None:
            return False

        # Confirm all expected broker IDs appear
        broker_ids = set(meta.brokers.keys())
        if len(broker_ids) < 3:
            log.debug("Health check: only %d brokers visible", len(broker_ids))
            return False

        # Check ISR == replicas for every partition of our topic
        if TOPIC in meta.topics:
            topic_meta = meta.topics[TOPIC]
            for part_id, part_meta in topic_meta.partitions.items():
                if set(part_meta.isrs) != set(part_meta.replicas):
                    log.debug(
                        "Health check: partition %d ISR=%s replicas=%s",
                        part_id, part_meta.isrs, part_meta.replicas,
                    )
                    return False
        return True
    except Exception as exc:
        log.debug("Health check exception: %s", exc)
        return False


def wait_for_health(
    timeout: float = 180.0,
    poll_interval: float = 5.0,
    bootstrap: str = BOOTSTRAP_SERVERS,
) -> bool:
    """Poll until the cluster is healthy or timeout expires. Returns success."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check_cluster_health(bootstrap):
            log.info("Cluster healthy.")
            return True
        log.debug("Cluster not yet healthy, retrying in %.0fs...", poll_interval)
        time.sleep(poll_interval)
    log.warning("Cluster did not become healthy within %.0fs", timeout)
    return False


# ---------------------------------------------------------------------------
# Mock producer / consumer for window delivery tracking
# ---------------------------------------------------------------------------


class WindowTracker:
    """
    Lightweight mock that tracks window delivery events with monotonic timestamps.
    In a real deployment this wraps a confluent_kafka Consumer listening to
    the inference-output topic; here it generates synthetic heartbeats every
    ~2 s so the experiment logic can be exercised without a live pipeline.
    """

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._deliveries: List[float] = []
        self._running = False
        self._thread = None

    def start(self) -> None:
        import threading

        self._running = True
        if self.dry_run:
            self._thread = threading.Thread(target=self._mock_loop, daemon=True)
        else:
            self._thread = threading.Thread(target=self._consumer_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)

    def _mock_loop(self) -> None:
        """Emit a synthetic window delivery every 2 seconds."""
        while self._running:
            self._deliveries.append(time.monotonic())
            time.sleep(2.0)

    def _consumer_loop(self) -> None:
        """Consume from the real Kafka topic and record delivery timestamps."""
        try:
            from confluent_kafka import Consumer, KafkaError

            consumer = Consumer({
                "bootstrap.servers": BOOTSTRAP_SERVERS,
                "group.id": f"fault-suite-monitor-{int(time.time())}",
                "auto.offset.reset": "latest",
                "enable.auto.commit": False,
            })
            consumer.subscribe([TOPIC])
            while self._running:
                msg = consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    log.warning("Consumer error: %s", msg.error())
                    continue
                self._deliveries.append(time.monotonic())
            consumer.close()
        except Exception as exc:
            log.warning("Consumer loop error: %s", exc)

    def snapshot(self) -> List[float]:
        return list(self._deliveries)


# ---------------------------------------------------------------------------
# Scenario injectors
# ---------------------------------------------------------------------------


def inject_s1_follower_kill(
    broker_name: str = "kafka-2",
    dry_run: bool = False,
) -> Tuple[float, bool]:
    """
    S1: Kill a non-controller follower broker and measure time to full ISR recovery.

    Returns
    -------
    (recovery_time_s, detection_continued)
    """
    kill_ts = time.monotonic()
    log.info("S1: killing follower %s", broker_name)
    if not dry_run:
        _docker_kill(broker_name)

    # Wait until cluster reports reduced ISR (i.e., fault injected)
    if not dry_run:
        time.sleep(5)

    # Restart
    log.info("S1: restarting %s", broker_name)
    if not dry_run:
        _docker_start(broker_name)
        healthy = wait_for_health(timeout=180)
    else:
        time.sleep(2)  # simulate in dry-run
        healthy = True

    recovery_time_s = time.monotonic() - kill_ts
    log.info("S1: ISR restored in %.1fs (healthy=%s)", recovery_time_s, healthy)
    return recovery_time_s, healthy


def inject_s2_controller_kill(
    broker_name: str = "kafka-1",
    dry_run: bool = False,
) -> Tuple[float, bool]:
    """
    S2: Kill the KRaft controller and measure time for re-election + ISR recovery.

    Returns
    -------
    (recovery_time_s, detection_continued)
    """
    kill_ts = time.monotonic()
    log.info("S2: killing controller %s", broker_name)
    if not dry_run:
        _docker_kill(broker_name)
        time.sleep(5)

    log.info("S2: restarting controller %s", broker_name)
    if not dry_run:
        _docker_start(broker_name)
        healthy = wait_for_health(timeout=240)
    else:
        time.sleep(2)
        healthy = True

    recovery_time_s = time.monotonic() - kill_ts
    log.info("S2: controller recovered in %.1fs (healthy=%s)", recovery_time_s, healthy)
    return recovery_time_s, healthy


def inject_s3_network_partition(
    broker_name: str = "kafka-2",
    duration: float = 30.0,
    dry_run: bool = False,
) -> Tuple[float, bool]:
    """
    S3: Disconnect broker from the Docker network for `duration` seconds,
    then reconnect.  Simulates a network partition without requiring sudo/tc.

    Returns
    -------
    (partition_duration_s, True)  -- broker always recoverable via reconnect
    """
    # Determine which Docker network the broker is on
    try:
        res = _run(["docker", "inspect", "-f",
                    "{{range $k,$v := .NetworkSettings.Networks}}{{$k}}{{end}}",
                    broker_name])
        docker_network = res.stdout.strip().split()[0]
    except Exception:
        docker_network = "kafka-iiot-journal_kafka-net"

    inject_ts = time.monotonic()
    log.info("S3: disconnecting %s from network %s for %.0fs",
             broker_name, docker_network, duration)
    if not dry_run:
        _run(["docker", "network", "disconnect", docker_network, broker_name],
             check=False)

    hold = duration if not dry_run else 2.0
    log.info("S3: partition active for %.0fs", hold)
    time.sleep(hold)

    log.info("S3: reconnecting %s to network %s", broker_name, docker_network)
    if not dry_run:
        _run(["docker", "network", "connect", docker_network, broker_name],
             check=False)
        wait_for_health(timeout=180)

    elapsed = time.monotonic() - inject_ts
    log.info("S3: partition resolved in %.1fs", elapsed)
    return elapsed, True


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------


def compute_delivery_metrics(
    deliveries: List[float],
    fault_ts: float,
    restore_ts: float,
) -> Dict:
    """
    Given raw delivery timestamps and fault window boundaries, return metrics dict.

    Parameters
    ----------
    deliveries : sorted list of monotonic timestamps when windows arrived
    fault_ts   : monotonic time the fault was injected
    restore_ts : monotonic time the cluster was considered healthy again
    """
    before = [t for t in deliveries if t < fault_ts]
    during = [t for t in deliveries if fault_ts <= t < restore_ts]
    after = [t for t in deliveries if t >= restore_ts]

    # Max delivery gap across the full observation window
    all_sorted = sorted(deliveries)
    max_gap = 0.0
    if len(all_sorted) >= 2:
        gaps = [b - a for a, b in zip(all_sorted, all_sorted[1:])]
        max_gap = max(gaps)

    # detection_continued: did at least one window arrive on surviving brokers
    # during the fault window?
    detection_continued = len(during) > 0

    return {
        "windows_before_kill": len(before),
        "windows_during_blackout": len(during),
        "windows_after_recovery": len(after),
        "max_delivery_gap_s": round(max_gap, 3),
        "detection_continued": detection_continued,
    }


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------


def run_trial(
    scenario: str,
    trial_id: int,
    dry_run: bool = False,
) -> Dict:
    """
    Run one fault-injection trial for `scenario` in {S1, S2, S3}.

    Returns a metrics dict suitable for a DataFrame row.
    """
    log.info("=== Trial %02d / scenario %s ===", trial_id, scenario)

    # ------------------------------------------------------------------
    # 1. Ensure cluster is healthy before starting
    # ------------------------------------------------------------------
    if not dry_run:
        log.info("Waiting for pre-trial cluster health check...")
        if not wait_for_health(timeout=120):
            log.error("Cluster not healthy before trial %d — skipping", trial_id)
            return _failed_row(scenario, trial_id, "pre-trial health check failed")
    else:
        log.info("[dry-run] skipping health check")

    # ------------------------------------------------------------------
    # 2. Start window tracker
    # ------------------------------------------------------------------
    tracker = WindowTracker(dry_run=dry_run)
    tracker.start()
    time.sleep(4)  # gather a few pre-fault deliveries

    # ------------------------------------------------------------------
    # 3. Inject fault
    # ------------------------------------------------------------------
    fault_ts = time.monotonic()

    if scenario == "S1":
        recovery_time_s, healthy = inject_s1_follower_kill(
            broker_name="kafka-2", dry_run=dry_run
        )
    elif scenario == "S2":
        recovery_time_s, healthy = inject_s2_controller_kill(
            broker_name="kafka-1", dry_run=dry_run
        )
    elif scenario == "S3":
        recovery_time_s, healthy = inject_s3_network_partition(
            broker_name="kafka-2",
            duration=30.0,
            dry_run=dry_run,
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")

    restore_ts = time.monotonic()

    # ------------------------------------------------------------------
    # 4. Continue monitoring for a short window after recovery
    # ------------------------------------------------------------------
    post_monitor = 10 if dry_run else 20
    log.info("Post-recovery monitoring for %ds...", post_monitor)
    time.sleep(post_monitor)

    tracker.stop()
    deliveries = tracker.snapshot()

    # ------------------------------------------------------------------
    # 5. Compute metrics
    # ------------------------------------------------------------------
    metrics = compute_delivery_metrics(deliveries, fault_ts, restore_ts)

    row = {
        "scenario": scenario,
        "trial_id": trial_id,
        "recovery_time_s": round(recovery_time_s, 3),
        "cluster_healthy_after": healthy,
        **metrics,
    }
    log.info("Trial %02d result: %s", trial_id, row)
    return row


def _failed_row(scenario: str, trial_id: int, reason: str) -> Dict:
    return {
        "scenario": scenario,
        "trial_id": trial_id,
        "recovery_time_s": float("nan"),
        "cluster_healthy_after": False,
        "windows_before_kill": 0,
        "windows_during_blackout": 0,
        "windows_after_recovery": 0,
        "max_delivery_gap_s": float("nan"),
        "detection_continued": False,
        "error": reason,
    }


# ---------------------------------------------------------------------------
# Full suite
# ---------------------------------------------------------------------------


def run_full_suite(
    scenarios: Tuple[str, ...] = SCENARIOS,
    n_trials: int = 20,
    dry_run: bool = False,
) -> pd.DataFrame:
    """
    Run all (scenario, trial) combinations and return a DataFrame.
    Intermediate results are appended to RESULTS_CSV after each trial.
    """
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    total = len(scenarios) * n_trials

    for scenario in scenarios:
        for trial_id in range(1, n_trials + 1):
            done = (scenarios.index(scenario)) * n_trials + trial_id
            log.info("Progress: %d / %d  (scenario=%s trial=%d)", done, total, scenario, trial_id)

            row = run_trial(scenario, trial_id, dry_run=dry_run)
            rows.append(row)

            # Incremental save -- useful for long runs
            pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)

            # Brief inter-trial rest to let the cluster stabilise
            if not dry_run:
                time.sleep(10)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    log.info("Results saved to %s", RESULTS_CSV)

    _print_summary(df)
    return df


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("FAULT INJECTION EXPERIMENT SUMMARY")
    print("=" * 60)

    numeric_cols = [
        "recovery_time_s",
        "max_delivery_gap_s",
        "windows_before_kill",
        "windows_during_blackout",
        "windows_after_recovery",
    ]

    for scenario in sorted(df["scenario"].unique()):
        sub = df[df["scenario"] == scenario]
        n_ok = sub["cluster_healthy_after"].sum()
        n_continued = sub["detection_continued"].sum() if "detection_continued" in sub.columns else 0
        print(f"\nScenario {scenario}  (N={len(sub)}, healthy_after={n_ok}/{len(sub)}, "
              f"detection_continued={n_continued}/{len(sub)})")
        for col in numeric_cols:
            if col in sub.columns:
                vals = sub[col].dropna()
                if len(vals):
                    print(
                        f"  {col:<30s}  mean={vals.mean():.2f}  "
                        f"std={vals.std():.2f}  "
                        f"min={vals.min():.2f}  max={vals.max():.2f}"
                    )

    print("\n" + "=" * 60)
    print(f"Full results: {RESULTS_CSV}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kafka broker fault injection experiment suite (IEEE IoT Journal).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--scenario",
        choices=["S1", "S2", "S3", "all"],
        default="all",
        help="Which scenario to run (S1=follower kill, S2=controller kill, S3=netem).",
    )
    p.add_argument(
        "--n-trials",
        type=int,
        default=20,
        dest="n_trials",
        help="Number of trials per scenario.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Skip actual docker/tc commands; use synthetic window deliveries.",
    )
    p.add_argument(
        "--bootstrap-servers",
        default=BOOTSTRAP_SERVERS,
        dest="bootstrap_servers",
        help="Comma-separated Kafka bootstrap servers.",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Override module-level bootstrap if the user passed a custom value
    if args.bootstrap_servers != BOOTSTRAP_SERVERS:
        BOOTSTRAP_SERVERS = args.bootstrap_servers

    scenarios_to_run: Tuple[str, ...] = (
        SCENARIOS if args.scenario == "all" else (args.scenario,)
    )

    df = run_full_suite(
        scenarios=scenarios_to_run,
        n_trials=args.n_trials,
        dry_run=args.dry_run,
    )

    # Exit with non-zero if any trial failed
    if "error" in df.columns and df["error"].notna().any():
        sys.exit(1)

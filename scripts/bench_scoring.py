"""Benchmark baseline vs prepared-reference scoring latency."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from essay_scoring.scoring.orchestrator import score_essay
from essay_scoring.scoring.runtime import load_scoring_runtime, prepare_reference


@dataclass(slots=True)
class BenchmarkResult:
    """Summary stats for one benchmark mode."""

    latencies_ms: list[float]

    @property
    def median_ms(self) -> float:
        return statistics.median(self.latencies_ms)

    @property
    def p95_ms(self) -> float:
        if len(self.latencies_ms) < 2:
            return self.latencies_ms[0]
        return statistics.quantiles(self.latencies_ms, n=100, method="inclusive")[94]

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.latencies_ms)


def _build_inputs(essay_count: int) -> tuple[str, list[str]]:
    reference = (
        "Photosynthesis is the process by which green plants and some organisms convert light energy "
        "into chemical energy. Carbon dioxide and water are transformed into glucose and oxygen in "
        "the chloroplast using chlorophyll."
    )
    essays = [
        (
            "Photosynthesis lets plants use sunlight to make food. They take in carbon dioxide and water "
            "and create glucose plus oxygen."
        ),
        (
            "Green plants produce glucose through photosynthesis in chloroplasts. Light captured by "
            "chlorophyll drives the reaction that releases oxygen."
        ),
        (
            "Plants absorb sunlight and use it to convert CO2 and H2O into sugar and oxygen. "
            "This process stores energy in chemical form."
        ),
        (
            "The process in chloroplasts uses chlorophyll to capture light. Carbon dioxide and water "
            "become glucose while oxygen is produced."
        ),
        (
            "Photosynthesis changes light to chemical energy. Plants synthesize glucose from carbon "
            "dioxide and water and emit oxygen."
        ),
    ]
    if essay_count <= len(essays):
        return reference, essays[:essay_count]
    expanded: list[str] = []
    for index in range(essay_count):
        expanded.append(essays[index % len(essays)])
    return reference, expanded


def _time_mode(
    essays: list[str],
    reference: str,
    *,
    warmup: int,
    runs: int,
    use_prepared: bool,
) -> BenchmarkResult:
    runtime = load_scoring_runtime()
    prepared = prepare_reference(reference, runtime=runtime) if use_prepared else None

    for _ in range(warmup):
        for essay in essays:
            score_essay(essay=essay, reference=prepared or reference, runtime=runtime)

    latencies_ms: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        for essay in essays:
            score_essay(essay=essay, reference=prepared or reference, runtime=runtime)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return BenchmarkResult(latencies_ms=latencies_ms)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark essay scoring baseline vs prepared reference.")
    parser.add_argument("--runs", type=int, default=5, help="Measured runs per mode.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per mode.")
    parser.add_argument("--essays", type=int, default=5, help="Number of essays scored per run.")
    args = parser.parse_args()

    reference, essays = _build_inputs(args.essays)

    baseline = _time_mode(essays, reference, warmup=args.warmup, runs=args.runs, use_prepared=False)
    prepared = _time_mode(essays, reference, warmup=args.warmup, runs=args.runs, use_prepared=True)

    median_improvement = ((baseline.median_ms - prepared.median_ms) / baseline.median_ms) * 100.0
    p95_improvement = ((baseline.p95_ms - prepared.p95_ms) / baseline.p95_ms) * 100.0
    mean_improvement = ((baseline.mean_ms - prepared.mean_ms) / baseline.mean_ms) * 100.0

    print("Benchmark settings")
    print(f"- essays_per_run: {len(essays)}")
    print(f"- warmup_runs: {args.warmup}")
    print(f"- measured_runs: {args.runs}")
    print("")
    print("Baseline (reference as str)")
    print(f"- median_ms: {baseline.median_ms:.2f}")
    print(f"- p95_ms: {baseline.p95_ms:.2f}")
    print(f"- mean_ms: {baseline.mean_ms:.2f}")
    print("")
    print("Prepared reference")
    print(f"- median_ms: {prepared.median_ms:.2f}")
    print(f"- p95_ms: {prepared.p95_ms:.2f}")
    print(f"- mean_ms: {prepared.mean_ms:.2f}")
    print("")
    print("Improvement")
    print(f"- median_pct: {median_improvement:.2f}%")
    print(f"- p95_pct: {p95_improvement:.2f}%")
    print(f"- mean_pct: {mean_improvement:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

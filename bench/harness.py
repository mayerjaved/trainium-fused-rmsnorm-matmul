"""Timing, environment capture and CSV output. No Neuron imports here."""

from __future__ import annotations

import csv
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable


@dataclass
class Timing:
    median_us: float
    p10_us: float
    p90_us: float
    iters: int


def time_callable(fn: Callable, *args, warmup: int = 10, iters: int = 100) -> Timing:
    """Wall-clock time per call.

    For a torch_neuronx traced module this includes copying x to the device and
    y back. Both the baseline and the kernels are measured the same way, so the
    comparison is fair, but small shapes are dominated by that overhead. Device
    time from the profiler (docs/hardware-runbook.md) is the number that goes in
    the README; this is the quick check.
    """
    for _ in range(warmup):
        fn(*args)
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn(*args)
        samples.append((time.perf_counter_ns() - t0) / 1e3)
    q = statistics.quantiles(samples, n=10)
    return Timing(statistics.median(samples), q[0], q[-1], iters)


def env_info() -> dict[str, str]:
    info = {"host": platform.node(), "python": platform.python_version()}
    for pkg in ("neuronx-cc", "torch-neuronx", "torch", "nki"):
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = ""
    return info


def append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def flatten(timing: Timing) -> dict:
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(timing).items()}

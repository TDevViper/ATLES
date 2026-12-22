"""Memory guard, thread capping, and device selection utilities for Apple Silicon."""

from __future__ import annotations

import gc
import os
import threading
from typing import Any

import psutil

DEFAULT_LIMIT_GB = 9.0
DEFAULT_THREADS = 4


def get_device(task: str = "rl") -> str:
    """Select CPU for small MLP RL policies and MPS for vision/transformer workloads."""
    import torch

    if task in {"vision", "nlu_transformer"} and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def configure_runtime(
    cpu_threads: int = DEFAULT_THREADS,
    mps_memory_fraction: float | None = 0.5,
) -> None:
    """Cap CPU thread counts and optionally limit MPS working-set fraction."""
    threads = str(cpu_threads)
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads
    os.environ["OPENBLAS_NUM_THREADS"] = threads

    try:
        import torch

        torch.set_num_threads(cpu_threads)
        if mps_memory_fraction is not None and torch.backends.mps.is_available():
            torch.mps.set_per_process_memory_fraction(mps_memory_fraction)
    except Exception:
        # Gracefully continue if torch is absent or MPS fraction API differs by version.
        pass


def get_process_rss_gb(include_children: bool = True) -> float:
    """Return current process RSS memory usage in gigabytes (decimal GB)."""
    proc = psutil.Process(os.getpid())
    total_bytes = proc.memory_info().rss
    if include_children:
        for child in proc.children(recursive=True):
            try:
                total_bytes += child.memory_info().rss
            except psutil.NoSuchProcess:
                pass
    return total_bytes / 1e9


def start_memory_guard(
    limit_gb: float = DEFAULT_LIMIT_GB,
    interval: float = 2.0,
    include_children: bool = True,
) -> threading.Event:
    """Start a daemon thread that exits the process if RSS exceeds limit_gb.

    Returns a stop Event so tests or short runs can cleanly stop the watcher.
    """
    stop_event = threading.Event()
    proc = psutil.Process(os.getpid())

    def watch() -> None:
        while not stop_event.is_set():
            used = proc.memory_info().rss / 1e9
            if include_children:
                for child in proc.children(recursive=True):
                    try:
                        used += child.memory_info().rss / 1e9
                    except psutil.NoSuchProcess:
                        pass
            if used > limit_gb:
                print(
                    f"[ATLAS MemoryGuard] {used:.2f} GB exceeds limit of {limit_gb:.2f} GB. "
                    "Exiting.",
                    flush=True,
                )
                os._exit(1)
            stop_event.wait(interval)

    thread = threading.Thread(target=watch, name="atlas-memory-guard", daemon=True)
    thread.start()
    return stop_event


class PeakMemoryTracker:
    """Context manager that samples peak RSS memory usage in GB."""

    def __init__(self, interval: float = 0.25, include_children: bool = True) -> None:
        self.interval = interval
        self.include_children = include_children
        self.peak_gb: float = 0.0
        self.start_gb: float = 0.0
        self.end_gb: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            current = get_process_rss_gb(include_children=self.include_children)
            if current > self.peak_gb:
                self.peak_gb = current
            self._stop.wait(self.interval)

    def __enter__(self) -> PeakMemoryTracker:
        self.start_gb = get_process_rss_gb(include_children=self.include_children)
        self.peak_gb = self.start_gb
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="atlas-peak-mem", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.end_gb = get_process_rss_gb(include_children=self.include_children)
        self.peak_gb = max(self.peak_gb, self.end_gb)


def cleanup_memory() -> None:
    """Run garbage collection and clear MPS cache if available."""
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass

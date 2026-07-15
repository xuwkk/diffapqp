"""Util functions during training"""

from __future__ import annotations

import contextlib
import os
import threading
import time

import numpy as np
import torch
from torch.utils.data import Dataset

RESOURCE_SAMPLE_INTERVAL_SECONDS = 0.05

try:
    import psutil
except ImportError:
    psutil = None


class ResourceUsageSampler:
    """Sample process CPU usage and system-wide memory usage."""

    def __init__(self, interval=RESOURCE_SAMPLE_INTERVAL_SECONDS):
        self.interval = interval
        self.cpu_samples = []
        self.cpu_sample_durations = []
        self.memory_samples_mb = []
        self.baseline_memory_mb = np.nan
        self._running = False
        self._thread = None
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        self._last_cpu_times = {}
        self._last_cpu_sample_time = None
        self._last_cpu_sample_duration = np.nan

    def _child_processes(self):
        if self._process is None:
            return []
        try:
            return self._process.children(recursive=True)
        except psutil.Error:
            return []

    @staticmethod
    def _process_key(process):
        try:
            return process.pid, process.create_time()
        except psutil.Error:
            return None

    @staticmethod
    def _process_cpu_time(process):
        try:
            cpu_times = process.cpu_times()
        except psutil.Error:
            return None
        return float(cpu_times.user + cpu_times.system)

    def _sample_cpu_percent(self):
        if self._process is None:
            return np.nan

        now = time.monotonic()
        wall_delta = (
            None
            if self._last_cpu_sample_time is None
            else now - self._last_cpu_sample_time
        )
        current_cpu_times = {}
        cpu_time_delta = 0.0

        # Compute CPU usage from process CPU-time deltas instead of
        # psutil.cpu_percent(interval=None). cpu_percent is stateful per
        # Process object, so rediscovering child processes on every sample can
        # severely undercount multiprocessing workers.
        for process in [self._process, *self._child_processes()]:
            key = self._process_key(process)
            if key is None:
                continue
            cpu_time = self._process_cpu_time(process)
            if cpu_time is None:
                continue
            current_cpu_times[key] = cpu_time

            previous_cpu_time = self._last_cpu_times.get(key)
            if previous_cpu_time is not None:
                cpu_time_delta += max(0.0, cpu_time - previous_cpu_time)

        self._last_cpu_times = current_cpu_times
        self._last_cpu_sample_time = now

        if wall_delta is None or wall_delta <= 0:
            self._last_cpu_sample_duration = np.nan
            return np.nan
        self._last_cpu_sample_duration = wall_delta
        return 100.0 * cpu_time_delta / wall_delta

    def _sample_memory_mb(self):
        if psutil is None:
            return np.nan
        try:
            return psutil.virtual_memory().used / (1024.0**2)
        except psutil.Error:
            return np.nan

    def _run(self):
        while self._running:
            time.sleep(self.interval)
            if not self._running:
                break
            self.cpu_samples.append(self._sample_cpu_percent())
            self.cpu_sample_durations.append(self._last_cpu_sample_duration)
            self.memory_samples_mb.append(self._sample_memory_mb())

    def __enter__(self):
        if self._process is None:
            return self
        self.baseline_memory_mb = self._sample_memory_mb()
        self._sample_cpu_percent()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._running = False
        if self._thread is not None:
            self._thread.join()
        if self._process is not None:
            self.cpu_samples.append(self._sample_cpu_percent())
            self.cpu_sample_durations.append(self._last_cpu_sample_duration)
            self.memory_samples_mb.append(self._sample_memory_mb())

    def summary(self):
        cpu_samples = np.asarray(self.cpu_samples, dtype=float)
        cpu_durations = np.asarray(self.cpu_sample_durations, dtype=float)
        cpu_mask = (
            np.isfinite(cpu_samples)
            & np.isfinite(cpu_durations)
            & (cpu_durations > 0)
        )
        cpu_samples = cpu_samples[cpu_mask]
        cpu_durations = cpu_durations[cpu_mask]
        memory_samples = np.asarray(self.memory_samples_mb, dtype=float)
        memory_samples = memory_samples[np.isfinite(memory_samples)]

        mean_percent = (
            float(np.average(cpu_samples, weights=cpu_durations))
            if cpu_samples.size > 0
            else np.nan
        )
        peak_percent = float(np.max(cpu_samples)) if cpu_samples.size > 0 else np.nan
        memory_mean_mb = float(np.mean(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_peak_mb = float(np.max(memory_samples)) if memory_samples.size > 0 else np.nan
        memory_mean_delta_mb = memory_mean_mb - self.baseline_memory_mb
        memory_peak_delta_mb = memory_peak_mb - self.baseline_memory_mb

        return {
            "cpu_mean_percent": mean_percent,
            "cpu_peak_percent": peak_percent,
            "effective_cores_mean": mean_percent / 100.0,
            "effective_cores_peak": peak_percent / 100.0,
            "system_memory_baseline_mb": float(self.baseline_memory_mb),
            "system_memory_mean_mb": memory_mean_mb,
            "system_memory_peak_mb": memory_peak_mb,
            "system_memory_mean_delta_mb": memory_mean_delta_mb,
            "system_memory_peak_delta_mb": memory_peak_delta_mb,
        }


def cpu_stats_from_sampler(resource_sampler):
    """Extract process CPU statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "cpu_mean_percent": resource_stats["cpu_mean_percent"],
        "cpu_peak_percent": resource_stats["cpu_peak_percent"],
        "effective_cores_mean": resource_stats["effective_cores_mean"],
        "effective_cores_peak": resource_stats["effective_cores_peak"],
    }


def memory_stats_from_sampler(resource_sampler):
    """Extract system-memory statistics from a resource sampler."""
    resource_stats = resource_sampler.summary()
    return {
        "system_memory_baseline_mb": resource_stats["system_memory_baseline_mb"],
        "system_memory_mean_mb": resource_stats["system_memory_mean_mb"],
        "system_memory_peak_mb": resource_stats["system_memory_peak_mb"],
        "system_memory_mean_delta_mb": resource_stats["system_memory_mean_delta_mb"],
        "system_memory_peak_delta_mb": resource_stats["system_memory_peak_delta_mb"],
    }
    
def objective_loss_batch_from_solution(solution, q_batch, problem_type, P_matrix):
    """Evaluate the benchmark QP/LP objective for a batch of primal solutions."""
    if problem_type == "qp":
        P_tensor = torch.as_tensor(P_matrix, dtype=solution.dtype, device=solution.device)
        return 0.5 * torch.einsum(
            "bi,ij,bj->b",
            solution, P_tensor, solution,
        ) + torch.einsum("bi,bi->b", q_batch, solution)
    return torch.einsum("bi,bi->b", q_batch, solution)

def cosine_similarity_numpy(x, y):
    x_flatten = np.asarray(x).reshape(x.shape[0], -1)
    y_flatten = np.asarray(y).reshape(y.shape[0], -1)
    if x_flatten.shape != y_flatten.shape:
        raise ValueError(
            f"cosine_similarity_numpy expects matching shapes, got {x_flatten.shape} and {y_flatten.shape}."
        )
    dot = np.einsum("bi,bi->b", x_flatten, y_flatten)
    denom = np.linalg.norm(x_flatten, axis=1) * np.linalg.norm(y_flatten, axis=1)
    cosine = dot / np.maximum(denom, 1e-12)
    return float(np.mean(cosine))

def rel_error_numpy(reference, target):
    return np.mean(np.abs(reference - target) / np.maximum(np.abs(reference), 1e-12))

"""Temporal block-bootstrap uncertainty, autocorrelation, and stationarity diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as scipy_stats


def temporal_block_ids(
    times_ns: np.ndarray | list[float],
    begin_ns: float,
    end_ns: float,
    block_length_ns: float,
) -> tuple[np.ndarray, int]:
    """Assign each monotonically increasing timestamp to a contiguous temporal block.

    Half-open intervals are used across [begin_ns, end_ns), with the final endpoint
    clipped into the last block.
    """
    times = np.asarray(times_ns, dtype=float)
    duration = float(end_ns) - float(begin_ns)
    if duration <= 0 or float(block_length_ns) <= 0:
        raise ValueError("end_ns - begin_ns and block_length_ns must be positive.")

    block_count = int(round(duration / float(block_length_ns)))
    if block_count < 2 or not math.isclose(
        block_count * float(block_length_ns), duration, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("The analysis window must contain an integer number of >= 2 complete blocks.")

    if (
        times.ndim != 1
        or len(times) == 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or times[0] < float(begin_ns) - 1e-6
        or times[-1] > float(end_ns) + 1e-6
    ):
        raise ValueError("Block times must be finite, strictly increasing, and within the analysis window.")

    ids = np.floor((times - float(begin_ns)) / float(block_length_ns)).astype(int)
    ids = np.clip(ids, 0, block_count - 1)
    if np.any(np.bincount(ids, minlength=block_count) == 0):
        raise ValueError("At least one temporal block contains no sampled frames.")
    return ids, block_count


def weighted_block_bootstrap_ci(
    block_means: np.ndarray,
    block_counts: np.ndarray,
    draws: np.ndarray | None = None,
    n_resamples: int = 2000,
    seed: int = 20260801,
    alpha: float = 0.05,
    feature_chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact weighted block-bootstrap percentile confidence intervals.

    Uses chunked matrix multiplication over feature columns so memory stays bounded
    even for hundreds of per-residue decomposition features.
    """
    means = np.asarray(block_means, dtype=float)
    if means.ndim == 1:
        means = means[:, None]
    counts = np.asarray(block_counts, dtype=float)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1.")

    n_blocks = means.shape[0]
    if (
        means.ndim != 2
        or n_blocks < 2
        or counts.shape != (n_blocks,)
        or not np.isfinite(means).all()
        or not np.isfinite(counts).all()
        or np.any(counts <= 0)
    ):
        raise ValueError("Invalid block_means or block_counts.")

    if draws is None:
        if n_resamples < 2:
            raise ValueError("n_resamples must be >= 2.")
        rng = np.random.default_rng(seed)
        draws_arr = rng.integers(0, n_blocks, size=(n_resamples, n_blocks), dtype=np.int64)
    else:
        draws_arr = np.asarray(draws)

    if (
        draws_arr.ndim != 2
        or not np.issubdtype(draws_arr.dtype, np.integer)
        or draws_arr.shape[1] != n_blocks
        or len(draws_arr) < 2
        or np.any(draws_arr < 0)
        or np.any(draws_arr >= n_blocks)
    ):
        raise ValueError("Invalid block resampling index matrix 'draws'.")

    multiplicities = np.zeros((len(draws_arr), n_blocks), dtype=float)
    for b_idx in range(n_blocks):
        multiplicities[:, b_idx] = (draws_arr == b_idx).sum(axis=1)

    weights = multiplicities * counts[None, :]
    weights /= weights.sum(axis=1, keepdims=True)

    q_low, q_high = alpha / 2.0, 1.0 - alpha / 2.0
    low = np.empty(means.shape[1], dtype=float)
    high = np.empty_like(low)
    for start in range(0, means.shape[1], feature_chunk):
        stop = min(start + feature_chunk, means.shape[1])
        samples = weights @ means[:, start:stop]
        low[start:stop], high[start:stop] = np.quantile(samples, [q_low, q_high], axis=0)
    return low, high


def autocorrelation_diagnostics(
    values: np.ndarray | list[float],
    spacing_ns: float,
    max_lag: int = 100,
) -> dict[str, Any]:
    """Estimate integrated autocorrelation time (tau) and effective sample size N_eff.

    Uses the first-nonpositive-lag truncation criterion on positive ACF lobes.
    """
    arr = np.asarray(values, dtype=float)
    empty: dict[str, Any] = {
        "tau_samples": np.nan,
        "tau_ns": np.nan,
        "effective_N_approx": np.nan,
        "status": "insufficient_or_nonfinite",
        "max_lag_samples": 0,
    }
    if arr.ndim != 1 or len(arr) < 4 or not np.isfinite(arr).all():
        return empty
    if not np.isfinite(spacing_ns) or spacing_ns <= 0:
        raise ValueError("spacing_ns must be positive and finite.")

    centered = arr - arr.mean()
    variance = float(np.mean(centered**2))
    if variance <= np.finfo(float).eps:
        return {**empty, "status": "constant_signal_undefined"}

    maximum_lag = min(len(arr) // 2, int(max_lag))
    positive: list[float] = []
    status = "first_nonpositive_lag"
    for lag in range(1, maximum_lag + 1):
        corr = float(np.mean(centered[:-lag] * centered[lag:]) / variance)
        if not np.isfinite(corr) or corr <= 0.0:
            break
        positive.append(corr)
    else:
        status = "positive_to_lag_limit_potentially_underestimated"

    tau = max(1.0, 1.0 + 2.0 * float(np.sum(positive)))
    return {
        "tau_samples": tau,
        "tau_ns": tau * float(spacing_ns),
        "effective_N_approx": min(float(len(arr)), float(len(arr)) / tau),
        "status": status,
        "max_lag_samples": maximum_lag,
    }


def stationarity_split_check(
    values: np.ndarray | list[float],
    drift_threshold: float | None = None,
) -> dict[str, Any]:
    """Compare first-half vs. second-half statistics to diagnose trajectory drift."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) < 4 or not np.isfinite(arr).all():
        raise ValueError("values must be a 1D finite array with at least 4 samples.")

    mid = len(arr) // 2
    first = arr[:mid]
    second = arr[mid:]
    mean_first = float(first.mean())
    mean_second = float(second.mean())
    sd_first = float(first.std(ddof=1)) if len(first) > 1 else 0.0
    sd_second = float(second.std(ddof=1)) if len(second) > 1 else 0.0
    delta = mean_second - mean_first
    abs_delta = abs(delta)

    if np.allclose(first, first[0]) and np.allclose(second, second[0]) and np.isclose(first[0], second[0]):
        t_stat, p_val = 0.0, 1.0
    else:
        t_res = scipy_stats.ttest_ind(first, second, equal_var=False)
        t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else np.nan
        p_val = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else np.nan

    exceeds: bool | None = None
    if drift_threshold is not None:
        exceeds = bool(abs_delta > float(drift_threshold))

    return {
        "n_first_half": int(len(first)),
        "n_second_half": int(len(second)),
        "mean_first_half": mean_first,
        "sd_first_half": sd_first,
        "mean_second_half": mean_second,
        "sd_second_half": sd_second,
        "delta_second_minus_first": float(delta),
        "abs_delta": float(abs_delta),
        "welch_t": t_stat,
        "welch_p_value": p_val,
        "exceeds_drift_threshold": exceeds,
    }

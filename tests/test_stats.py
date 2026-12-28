"""Unit tests for temporal block-bootstrap CIs, ACF diagnostics, and stationarity."""

import numpy as np
import pytest

from peptide_md.stats import (
    autocorrelation_diagnostics,
    stationarity_split_check,
    temporal_block_ids,
    weighted_block_bootstrap_ci,
)


def test_temporal_block_ids_exact_partition() -> None:
    times = np.linspace(0.0, 20.0, 21)
    ids, n_blocks = temporal_block_ids(times, begin_ns=0.0, end_ns=20.0, block_length_ns=5.0)
    assert n_blocks == 4
    assert ids[0] == 0
    assert ids[-1] == 3
    assert np.all(np.bincount(ids, minlength=4) > 0)


def test_temporal_block_ids_rejects_non_monotonic_times() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        temporal_block_ids([0.0, 2.0, 2.0, 10.0], begin_ns=0.0, end_ns=10.0, block_length_ns=5.0)


def test_weighted_block_bootstrap_ci_bounds_and_determinism() -> None:
    block_means = np.array(
        [
            [-12.0, -5.0],
            [-11.0, -4.5],
            [-10.0, -5.5],
            [-13.0, -6.0],
            [-11.5, -5.2],
        ]
    )
    block_counts = np.array([10, 10, 10, 10, 10])
    lo1, hi1 = weighted_block_bootstrap_ci(block_means, block_counts, n_resamples=500, seed=42)
    lo2, hi2 = weighted_block_bootstrap_ci(block_means, block_counts, n_resamples=500, seed=42)

    assert np.allclose(lo1, lo2)
    assert np.allclose(hi1, hi2)
    assert np.all(lo1 <= block_means.mean(axis=0))
    assert np.all(hi1 >= block_means.mean(axis=0))
    assert np.all(lo1 < hi1)


def test_autocorrelation_diagnostics_constant_and_correlated_series() -> None:
    const_diag = autocorrelation_diagnostics(np.ones(20), spacing_ns=1.0)
    assert const_diag["status"] == "constant_signal_undefined"
    assert np.isnan(const_diag["tau_samples"])

    # Strongly correlated AR(1) series (phi = 0.9) should have tau >> 1 and N_eff < N
    rng = np.random.default_rng(123)
    x = np.zeros(200)
    for i in range(1, len(x)):
        x[i] = 0.9 * x[i - 1] + rng.normal(0.0, 0.2)
    diag = autocorrelation_diagnostics(x, spacing_ns=0.5)
    assert diag["tau_samples"] > 2.0
    assert diag["tau_ns"] == pytest.approx(0.5 * diag["tau_samples"])
    assert diag["effective_N_approx"] < len(x)


def test_stationarity_split_check_detects_drift() -> None:
    stationary = np.tile([-10.0, -10.2, -9.8, -10.1], 10)
    res_stat = stationarity_split_check(stationary, drift_threshold=1.0)
    assert res_stat["exceeds_drift_threshold"] is False
    assert res_stat["abs_delta"] < 0.2

    drifted = np.concatenate([np.full(20, -12.0), np.full(20, -7.5)])
    res_drift = stationarity_split_check(drifted, drift_threshold=1.0)
    assert res_drift["exceeds_drift_threshold"] is True
    assert res_drift["delta_second_minus_first"] == pytest.approx(4.5)

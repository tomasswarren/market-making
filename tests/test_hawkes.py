from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from mm_acoes.data.hawkes import (
    N_EVENT_TYPES,
    HawkesParams,
    HawkesState,
    default_hawkes_params,
    next_event,
    scale_self_excitation,
)


def _simulate_all_events(params: HawkesParams, baseline: np.ndarray, t_max: float, seed: int):
    state = HawkesState(params)
    rng = np.random.default_rng(seed)
    t = 0.0
    times = []
    types = []
    while True:
        result = next_event(state, baseline, t, t_max, rng)
        if result is None:
            break
        t, event_type = result
        times.append(t)
        types.append(event_type)
    return np.array(times), np.array(types)


def test_no_excitation_interarrivals_match_poisson():
    alpha = np.zeros((N_EVENT_TYPES, N_EVENT_TYPES))
    beta = np.full(N_EVENT_TYPES, 1.0)
    params = HawkesParams(alpha=alpha, beta=beta)
    baseline = np.array([0.5, 0.5, 0.3, 0.3, 0.2, 0.2])

    times, _ = _simulate_all_events(params, baseline, t_max=2000.0, seed=1)
    interarrivals = np.diff(times)
    total_rate = baseline.sum()

    ks_stat, p_value = stats.kstest(interarrivals, "expon", args=(0, 1.0 / total_rate))
    assert p_value > 0.01


def test_event_type_indices_are_valid():
    params = default_hawkes_params()
    baseline = np.full(N_EVENT_TYPES, 0.1)
    _, types = _simulate_all_events(params, baseline, t_max=500.0, seed=2)
    assert len(types) > 0
    assert np.all(types >= 0) and np.all(types < N_EVENT_TYPES)


def test_day_boundary_never_exceeded():
    params = default_hawkes_params()
    baseline = np.full(N_EVENT_TYPES, 0.05)
    t_max = 100.0
    times, _ = _simulate_all_events(params, baseline, t_max=t_max, seed=3)
    if len(times) > 0:
        assert times.max() < t_max


def test_branching_ratio_below_one_normal_and_toxic():
    params = default_hawkes_params()
    assert params.branching_ratio() < 1.0

    toxic = scale_self_excitation(params, multiplier=1.8)
    assert toxic.branching_ratio() < 1.0
    assert toxic.branching_ratio() > params.branching_ratio()


def test_self_excitation_creates_positive_clustering_vs_poisson_null():
    baseline = np.array([0.3, 0.3, 0.2, 0.2, 0.15, 0.15])
    window = 5.0
    t_max = 4000.0

    excited_params = default_hawkes_params(decay=0.5, alpha_self=0.3, alpha_cross_replenish=0.15, alpha_mutual=0.1)
    assert excited_params.branching_ratio() < 1.0
    times_excited, _ = _simulate_all_events(excited_params, baseline, t_max, seed=11)

    null_params = HawkesParams(alpha=np.zeros((N_EVENT_TYPES, N_EVENT_TYPES)), beta=np.full(N_EVENT_TYPES, 0.5))
    times_null, _ = _simulate_all_events(null_params, baseline, t_max, seed=11)

    def bucket_counts(times, t_max, window):
        edges = np.arange(0, t_max + window, window)
        counts, _ = np.histogram(times, bins=edges)
        return counts

    counts_excited = bucket_counts(times_excited, t_max, window)
    counts_null = bucket_counts(times_null, t_max, window)

    acf_excited = np.corrcoef(counts_excited[:-1], counts_excited[1:])[0, 1]
    acf_null = np.corrcoef(counts_null[:-1], counts_null[1:])[0, 1]

    assert acf_excited > acf_null
    assert acf_excited > 0.05


def test_higher_baseline_produces_proportionally_more_events():
    alpha = np.zeros((N_EVENT_TYPES, N_EVENT_TYPES))
    beta = np.full(N_EVENT_TYPES, 1.0)
    params = HawkesParams(alpha=alpha, beta=beta)

    low = np.full(N_EVENT_TYPES, 0.05)
    high = low * 3

    times_low, _ = _simulate_all_events(params, low, t_max=3000.0, seed=5)
    times_high, _ = _simulate_all_events(params, high, t_max=3000.0, seed=5)

    ratio = len(times_high) / len(times_low)
    assert 2.0 < ratio < 4.0


def test_excitation_state_persists_across_param_swap():
    params_a = default_hawkes_params(alpha_self=0.3)
    state = HawkesState(params_a)
    state.bump(0)
    r_before = state.R.copy()

    params_b = scale_self_excitation(params_a, multiplier=2.0)
    state.params = params_b
    assert np.array_equal(state.R, r_before)
    assert state.params is params_b

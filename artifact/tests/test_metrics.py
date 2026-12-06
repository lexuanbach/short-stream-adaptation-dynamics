import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from dynabench.common import curve_metrics, hysteresis_window, perturbed_segment, scenario_grid, severity_schedule
from dynabench.vision import Policy, frozen_batch_statistics
from dynabench.timeseries import choose_stream_offset, probe_metrics


def _exponential_curve(total=80, onset=20, p_pre=0.9, p_imm=0.5, p_ss=0.8, tau=6.0):
    t = np.arange(total)
    curve = np.full(total, p_pre)
    after = t >= onset
    curve[after] = p_ss - (p_ss - p_imm) * np.exp(-(t[after] - onset) / tau)
    return curve


def _metrics(curve, shape="step", onset=20, release=50, period=15, **kw):
    n = len(curve)
    return curve_metrics(curve, np.zeros(n), np.full(n, 0.01), np.full(n, 100.0), 0.9, 0.85, shape, onset, release, period, **kw)


def test_schedule_shapes():
    assert severity_schedule(5, "step", 1.0, 20, 50, 15, 20) == 0.0
    assert severity_schedule(20, "step", 1.0, 20, 50, 15, 20) == 1.0
    assert severity_schedule(29, "ramp", 1.0, 20, 50, 15, 20) == pytest.approx(0.5)
    assert severity_schedule(39, "ramp", 1.0, 20, 50, 15, 20) == pytest.approx(1.0)
    assert severity_schedule(49, "pulse", 1.0, 20, 50, 15, 20) == 1.0
    assert severity_schedule(50, "pulse", 1.0, 20, 50, 15, 20) == 0.0
    assert severity_schedule(34, "recurring", 1.0, 20, 50, 15, 20) == 1.0
    assert severity_schedule(35, "recurring", 1.0, 20, 50, 15, 20) == 0.0
    assert severity_schedule(50, "recurring", 1.0, 20, 50, 15, 20) == 1.0


def test_segments_and_windows():
    assert perturbed_segment("step", 80, 20, 50, 15) == (20, 80)
    assert perturbed_segment("pulse", 80, 20, 50, 15) == (20, 50)
    assert perturbed_segment("recurring", 80, 20, 50, 15) == (20, 35)
    assert hysteresis_window("pulse", 80, 20, 50, 15, 10) == (60, 70)
    assert hysteresis_window("recurring", 80, 20, 50, 15, 10) == (72, 80)
    assert hysteresis_window("step", 80, 20, 50, 15, 10) is None


def test_decomposition_identity_and_half_life():
    curve = _exponential_curve()
    m = _metrics(curve)
    assert m["auc"] == pytest.approx(m["stationary_minus_transient"], abs=1e-12)
    # deficit halves when exp(-t/tau) term halves relative to the immediate impact: roughly tau*ln2 plus smoothing lag
    assert 3 <= m["t50"] <= 12
    assert m["t50_censored"] == 0.0
    assert m["overshoot"] == pytest.approx(0.0, abs=1e-9)
    assert m["forgetting"] == pytest.approx(0.05)
    assert m["recovery_fraction"] > 0.6
    assert m["safety_regret"] > 0


def test_censoring_and_overshoot():
    curve = np.full(80, 0.9)
    curve[20:] = 0.4  # never recovers
    m = _metrics(curve)
    assert m["t50"] == 60 and m["t50_censored"] == 1.0
    worse = curve.copy()
    worse[30:40] = 0.2  # deeper than the immediate impact
    m2 = _metrics(worse)
    assert m2["overshoot"] == pytest.approx(0.2, abs=1e-9)


def test_hysteresis_sign():
    curve = np.full(80, 0.9)
    curve[20:50] = 0.5
    curve[50:] = 0.8  # residual deficit after release
    m = _metrics(curve, shape="pulse")
    assert m["hysteresis"] == pytest.approx(0.1, abs=1e-9)


def test_no_impact_flag():
    curve = np.full(80, 0.9)
    m = _metrics(curve)
    assert m["no_impact"] == 1.0 and m["t50"] == 0.0 and np.isnan(m["recovery_fraction"])


def test_scenario_grid_counts():
    config = {"families": ["a", "b"], "severity_levels": [0.6, 1.0], "shapes": ["step", "ramp", "pulse", "recurring"], "compound_family": "compound"}
    grid = scenario_grid(config)
    assert len(grid) == 2 * 2 * 4 + 2
    assert sum(s["shape"] == "compound" for s in grid) == 2


def test_frozen_batch_statistics_restores_bn_flags():
    source = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2)).eval()
    policy = Policy.__new__(Policy)
    policy.model = source
    bn = source[0]
    bn.train()
    bn.track_running_stats = False
    with frozen_batch_statistics(policy):
        assert not bn.training
        assert bn.track_running_stats
    assert bn.training
    assert not bn.track_running_stats


def test_fixed_forecasting_offset_is_validated():
    config = {"fixed_stream_offsets_by_seed": {"0": 0, "1": 4289}}
    assert choose_stream_offset(6849, 2560, 123, 0, config) == 0
    assert choose_stream_offset(6849, 2560, 456, 1, config) == 4289
    with pytest.raises(ValueError):
        choose_stream_offset(6849, 2560, 456, 2, config)
    with pytest.raises(ValueError):
        choose_stream_offset(6849, 2560, 456, 1, {"fixed_stream_offsets_by_seed": {"1": 4290}})


def test_probe_metrics_preserve_raw_mse_below_the_skill_floor():
    class FixedPolicy:
        def predict(self, x):
            return torch.full((len(x), 2, 1), 10.0)

    x = torch.zeros(3, 4, 1)
    y = torch.ones(3, 2, 1)
    skill, mse, mse_naive = probe_metrics(FixedPolicy(), x, y)
    assert skill == -1.0
    assert mse == pytest.approx(81.0)
    assert mse_naive == pytest.approx(1.0, rel=1e-6)

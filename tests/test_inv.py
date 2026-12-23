import numpy as np
import pandas as pd

from invpolicy.core import (bootstrap_demand, calibrate_by_simulation, demand_history, make_skus, normal_loss, policy, rule_of_thumb, segment, simulate,
                            z_for_fill_rate)


def test_normal_loss_known_value():
    assert abs(normal_loss(0) - 0.3989) < 1e-3


def test_higher_fill_needs_more_safety_stock():
    assert z_for_fill_rate(0.99, 10, 20) > z_for_fill_rate(0.95, 10, 20) >= 0


def test_abc_split_follows_spend():
    skus = make_skus(200)
    seg = segment(skus, demand_history(skus))
    share = seg.groupby("abc").annual_value.sum() / seg.annual_value.sum()
    assert share["A"] > 0.7 and seg.abc.value_counts()["A"] < seg.abc.value_counts()["C"]


def test_lead_time_variability_raises_safety_stock():
    skus = make_skus(100)
    seg = segment(skus, demand_history(skus))
    with_lt = policy(seg).safety_stock.sum()
    without = policy(seg, use_lead_time_variability=False).safety_stock.sum()
    assert with_lt > without


def test_policy_beats_rule_of_thumb_on_fill():
    skus = make_skus(80)
    seg = segment(skus, demand_history(skus))
    good = simulate(policy(seg)).fill_rate.mean()
    naive = simulate(rule_of_thumb(seg)).fill_rate.mean()
    assert good > naive


def test_simulation_never_sells_more_than_demand():
    p = pd.DataFrame({"sku": ["X"], "mean_daily": [5.0], "dispersion": [1.0], "lead_mean": [10], "lead_cv": [0.2],
                      "reorder_point": [0.0], "order_qty": [1.0], "unit_cost": [10.0]})
    r = simulate(p).iloc[0]
    assert 0 <= r.fill_rate <= 1


def test_bootstrap_keeps_shape_and_only_resamples_history():
    skus = make_skus(20)
    hist = demand_history(skus, days=120)
    boot = bootstrap_demand(hist, days=365, seed=3)
    assert boot.shape == (20, 365)
    for i in range(20):
        assert set(np.unique(boot[i])) <= set(np.unique(hist[i]))


def test_calibration_meets_targets_on_its_own_paths_and_never_goes_negative():
    skus = make_skus(40)
    hist = demand_history(skus)
    seg = segment(skus, hist)
    base = policy(seg)
    cal = calibrate_by_simulation(base, hist, n_paths=4, rounds=10, seed=5)
    assert (cal.safety_stock >= 0).all()
    assert (cal.reorder_point == np.ceil(cal.d_mean * cal.lead_mean + cal.safety_stock)).all()
    # on the same bootstrapped paths, every SKU now meets its class fill-rate target
    target = cal.abc.map({"A": 0.99, "B": 0.97, "C": 0.92}).to_numpy()
    served = demand = 0.0
    for k in range(4):
        path = bootstrap_demand(hist, seed=5 + k)
        d = np.maximum(path.sum(1), 1)
        served = served + simulate(cal, seed=1005 + k, demand_paths=path).fill_rate.to_numpy() * d
        demand = demand + d
    assert (served / demand >= target - 1e-9).all()

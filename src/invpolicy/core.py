"""Data, segmentation, policy calculation and simulation for a distributor's SKUs.

Demand per SKU per day is intermittent or smooth (negative binomial), suppliers
have variable lead times, and stock is reviewed daily with a reorder point /
order-quantity policy (s, Q)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

HOLDING_RATE = 0.25      # annual carrying cost as share of unit cost (capital, space, obsolescence)
ORDER_COST = 60.0        # $ per purchase order (admin, receiving)


def make_skus(n: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mean_daily = rng.lognormal(0.5, 1.2, n).clip(0.05, 200)
    return pd.DataFrame({
        "sku": [f"SKU{i:04d}" for i in range(n)],
        "unit_cost": rng.lognormal(3.2, 0.9, n).round(2),
        "mean_daily": mean_daily,
        "dispersion": rng.choice([0.4, 1.0, 3.0], n, p=[0.3, 0.4, 0.3]),   # higher = lumpier demand
        "lead_mean": rng.choice([5, 10, 21, 35], n, p=[0.3, 0.35, 0.25, 0.1]),   # days; 35 = overseas
        "lead_cv": rng.choice([0.1, 0.25, 0.5], n, p=[0.4, 0.4, 0.2]),
    })


def demand_history(skus: pd.DataFrame, days: int = 365, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((len(skus), days), dtype=np.int64)
    for i, s in enumerate(skus.itertuples()):
        r = 1 / s.dispersion
        p = r / (r + s.mean_daily)
        out[i] = rng.negative_binomial(r, p, days)
    return out


def segment(skus: pd.DataFrame, hist: np.ndarray) -> pd.DataFrame:
    """ABC by annual spend (80/15/5), XYZ by coefficient of variation of weekly demand."""
    s = skus.copy()
    s["annual_units"] = hist.sum(1)
    s["annual_value"] = s.annual_units * s.unit_cost
    order = s.annual_value.sort_values(ascending=False)
    share = order.cumsum() / order.sum()
    s.loc[order.index, "abc"] = np.where(share <= 0.80, "A", np.where(share <= 0.95, "B", "C"))
    weekly = hist[:, : hist.shape[1] // 7 * 7].reshape(len(s), -1, 7).sum(2)
    cv = weekly.std(1) / np.maximum(weekly.mean(1), 1e-9)
    s["weekly_cv"] = cv.round(2)
    s["xyz"] = np.where(cv <= 0.5, "X", np.where(cv <= 1.0, "Y", "Z"))
    s["d_mean"] = hist.mean(1)
    s["d_std"] = hist.std(1)
    return s


FILL_RATE_BY_CLASS = {"A": 0.99, "B": 0.97, "C": 0.92}


def normal_loss(z):
    """Standard normal loss function G(z) = E[(Z - z)+]."""
    return norm.pdf(z) - z * (1 - norm.cdf(z))


def z_for_fill_rate(fill: float, sigma: float, q: float) -> float:
    """Smallest z whose expected shortage per cycle, sigma * G(z), is within (1 - fill) * Q."""
    if sigma <= 0:
        return 0.0
    target = (1 - fill) * q / sigma
    lo, hi = -3.0, 5.0
    for _ in range(60):                     # G is decreasing: bisection
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_loss(mid) > target else (lo, mid)
    return max(hi, 0.0)


def policy(s: pd.DataFrame, fill: dict | None = None, use_lead_time_variability: bool = True) -> pd.DataFrame:
    """Reorder point = expected lead-time demand + safety stock. Safety stock is sized to a
    target FILL RATE (share of demand served from stock), using a lead-time-demand sigma that
    combines daily demand variability and supplier lead-time variability. Order quantity = EOQ."""
    fill = fill or FILL_RATE_BY_CLASS
    p = s.copy()
    annual = p.d_mean * 365
    p["order_qty"] = np.maximum(np.ceil(np.sqrt(2 * annual * ORDER_COST / (HOLDING_RATE * p.unit_cost))), np.ceil(p.d_mean))
    lt_std = p.lead_mean * p.lead_cv * (1 if use_lead_time_variability else 0)
    sigma_ltd = np.sqrt(p.lead_mean * p.d_std ** 2 + (p.d_mean * lt_std) ** 2)
    z = [z_for_fill_rate(fill[c], sg, q) for c, sg, q in zip(p.abc, sigma_ltd, p.order_qty)]
    p["safety_stock"] = np.ceil(np.array(z) * sigma_ltd)
    p["reorder_point"] = np.ceil(p.d_mean * p.lead_mean + p.safety_stock)
    return p


def rule_of_thumb(s: pd.DataFrame, weeks_cover: float = 2.0, order_weeks: float = 4.0) -> pd.DataFrame:
    """What many small distributors do: reorder when stock falls below N weeks of average sales,
    order a month's worth, same rule for every item."""
    p = s.copy()
    p["reorder_point"] = np.ceil(p.d_mean * 7 * weeks_cover)
    p["order_qty"] = np.maximum(np.ceil(p.d_mean * 7 * order_weeks), 1)
    p["safety_stock"] = np.nan
    return p


def simulate(p: pd.DataFrame, days: int = 365, seed: int = 7, demand_paths: np.ndarray | None = None) -> pd.DataFrame:
    """Daily (s, Q) simulation with lost sales on fresh demand and stochastic lead times.
    Returns fill rate, average inventory value and order count per SKU.

    By default demand is drawn from each SKU's true generating process. Pass
    ``demand_paths`` (n_skus x days) to replay a given demand path instead, e.g. one
    bootstrapped from history, so a policy can be tuned without seeing the process
    it will be evaluated on."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, s in enumerate(p.itertuples()):
        if demand_paths is not None:
            demand = demand_paths[i, :days]
            # common random numbers: each SKU gets its own pre-drawn lead-time shocks, so a
            # change to one SKU's reorder point cannot reshuffle the lead times of any other
            lt_shocks = np.random.default_rng([seed, i]).standard_normal(days)
        else:
            r = 1 / s.dispersion
            prob = r / (r + s.mean_daily)
            demand = rng.negative_binomial(r, prob, days)
        on_hand = s.reorder_point + s.order_qty / 2
        pipeline: list[tuple[int, float]] = []
        served = inv_sum = orders = 0.0
        for t in range(days):
            arrived = sum(q for due, q in pipeline if due == t)
            pipeline = [(due, q) for due, q in pipeline if due != t]
            on_hand += arrived
            sold = min(on_hand, demand[t])
            served += sold
            on_hand -= sold
            position = on_hand + sum(q for _, q in pipeline)
            if position <= s.reorder_point:
                shock = lt_shocks[int(orders)] if demand_paths is not None else rng.normal()
                lt = max(1, int(round(s.lead_mean + shock * s.lead_mean * s.lead_cv)))
                pipeline.append((t + lt, s.order_qty))
                orders += 1
            inv_sum += on_hand
        rows.append({"sku": s.sku, "fill_rate": served / max(demand.sum(), 1), "avg_inventory_value": inv_sum / days * s.unit_cost,
                     "orders": orders, "lost_sales_value": (demand.sum() - served) * s.unit_cost})
    return pd.DataFrame(rows)


def bootstrap_demand(hist: np.ndarray, days: int = 365, block: int = 7, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap of each SKU's demand history: whole weeks are resampled so
    the lumpiness of the real series is kept, with no assumption about its distribution."""
    rng = np.random.default_rng(seed)
    n, h = hist.shape
    n_blocks = -(-days // block)
    starts = rng.integers(0, h - block + 1, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :days]
    return np.take_along_axis(hist, idx, axis=1)


def calibrate_by_simulation(p: pd.DataFrame, hist: np.ndarray, fill: dict | None = None, n_paths: int = 20,
                            rounds: int = 12, seed: int = 100) -> pd.DataFrame:
    """Correct the normal-approximation safety stock SKU by SKU.

    The fill-rate formula assumes normal lead-time demand, which undershoots for lumpy
    items and overshoots where large order quantities already protect the item. Here each
    SKU's safety stock is bisected (floored at zero) until its simulated fill rate, pooled
    over ``n_paths`` demand paths bootstrapped from *history*, just meets its class target.
    Lead times use their own seeds, so nothing from the evaluation run is reused."""
    fill = fill or FILL_RATE_BY_CLASS
    target = p.abc.map(fill).to_numpy()
    base_ss = p.safety_stock.to_numpy(dtype=float)
    ltd = (p.d_mean * p.lead_mean).to_numpy()
    paths = [bootstrap_demand(hist, seed=seed + k) for k in range(n_paths)]
    lo = np.zeros(len(p))
    hi = np.maximum(2 * base_ss, base_ss + 3 * np.sqrt(np.maximum(ltd, 1)) + 1)

    def pooled_fill(ss: np.ndarray) -> np.ndarray:
        q = p.assign(safety_stock=ss, reorder_point=np.ceil(ltd + ss))
        served = demand = 0.0
        for k, path in enumerate(paths):
            sim = simulate(q, seed=seed + 1000 + k, demand_paths=path)
            d = path.sum(1)
            served = served + sim.fill_rate.to_numpy() * np.maximum(d, 1)
            demand = demand + np.maximum(d, 1)
        return served / demand

    # make sure the upper end really meets the target; widen it where it doesn't
    for _ in range(3):
        short = pooled_fill(hi) < target
        if not short.any():
            break
        hi[short] *= 2
    for _ in range(rounds):
        mid = np.ceil((lo + hi) / 2)
        ok = pooled_fill(mid) >= target
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    hi[pooled_fill(np.zeros(len(p))) >= target] = 0.0   # bisection never tries zero itself
    out = p.copy()
    out["safety_stock_formula"] = base_ss
    out["safety_stock"] = hi
    out["reorder_point"] = np.ceil(ltd + hi)
    return out

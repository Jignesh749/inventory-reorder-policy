"""Compare a one-size-fits-all reorder rule with segmented, variability-aware policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .core import (HOLDING_RATE, ORDER_COST, calibrate_by_simulation, demand_history, make_skus, policy, rule_of_thumb,
                   segment, simulate)


def summarise(p: pd.DataFrame, sim: pd.DataFrame, gross_margin: float) -> dict:
    m = p[["sku", "abc", "unit_cost"]].merge(sim, on="sku")
    inv = m.avg_inventory_value.sum()
    holding = inv * HOLDING_RATE
    ordering = m.orders.sum() * ORDER_COST
    lost_margin = m.lost_sales_value.sum() / (1 - gross_margin) * gross_margin   # lost revenue x margin, priced from cost
    # demand-weighted fill rate per class (what customers experience)
    m["demand_value"] = m.lost_sales_value / (1 - m.fill_rate).clip(lower=1e-9)
    m.loc[m.fill_rate >= 0.999999, "demand_value"] = m.avg_inventory_value  # weight fallback when nothing was lost
    by_class = m.groupby("abc").apply(lambda g: (g.fill_rate * g.demand_value).sum() / g.demand_value.sum(), include_groups=False).round(3).to_dict()
    return {"avg_inventory_value": round(inv), "fill_rate_by_class": by_class,
            "skus_below_90pct_fill": int((m.fill_rate < 0.9).sum()),
            "annual_holding_cost": round(holding), "annual_ordering_cost": round(ordering), "annual_lost_margin": round(lost_margin),
            "total_annual_cost": round(holding + ordering + lost_margin)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skus", type=int, default=300)
    ap.add_argument("--gross-margin", type=float, default=0.35)
    ap.add_argument("--calibration-paths", type=int, default=20,
                    help="demand paths bootstrapped from history for simulation-calibrated safety stock (0 = skip)")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    skus = make_skus(a.skus)
    hist = demand_history(skus)
    seg = segment(skus, hist)
    policies = {
        "rule_of_thumb (2 wks cover, order 4 wks)": rule_of_thumb(seg),
        "flat 97% fill, ignores lead-time variability": policy(seg, {"A": 0.97, "B": 0.97, "C": 0.97}, use_lead_time_variability=False),
        "flat 97% fill, with lead-time variability": policy(seg, {"A": 0.97, "B": 0.97, "C": 0.97}),
        "segmented (A99/B97/C92) + lead-time variability": policy(seg),
    }
    best_name = "segmented (A99/B97/C92) + lead-time variability"
    if a.calibration_paths > 0:
        best_name = "segmented + safety stock calibrated by simulation on bootstrapped history"
        policies[best_name] = calibrate_by_simulation(policies["segmented (A99/B97/C92) + lead-time variability"], hist,
                                                      n_paths=a.calibration_paths)
    results = {name: summarise(p, simulate(p), a.gross_margin) for name, p in policies.items()}
    best = policies[best_name]
    cols = ["sku", "abc", "xyz", "unit_cost", "d_mean", "lead_mean", "lead_cv"]
    cols += ["safety_stock_formula"] if "safety_stock_formula" in best else []
    mix = pd.crosstab(seg.abc, seg.xyz).to_dict()

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    best[cols + ["safety_stock", "reorder_point", "order_qty"]] \
        .round(2).to_csv(out / "reorder_parameters.csv", index=False)
    report = {"skus": len(seg), "abc_xyz_mix": mix, "policies": results, "parameters_exported_from": best_name}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()

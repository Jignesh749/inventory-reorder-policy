# Inventory Reorder Policy: Service Level vs Working Capital

Sets **reorder points, safety stock and order quantities for 300 SKUs**, based on each item's value, how lumpy its demand is, and how unreliable its supplier's lead time is. Then it simulates a year of operations to show what each policy really costs.

## The problem

Distributors and retailers tie up most of their working capital in inventory, yet still run out of the items that matter. The common practice is one rule for everything: "reorder at two weeks of cover, order a month's worth". That overstocks slow, cheap items, understocks fast, expensive ones, and ignores the fact that an overseas supplier quoting 35 days sometimes takes 50.

## Approach

1. **ABC–XYZ segmentation**: A/B/C by annual spend (80/15/5%), X/Y/Z by week-to-week demand variability.
2. **Safety stock sized to a fill-rate target** (share of demand served from stock), using the normal loss function, with A items at 99%, B at 97% and C at 92%. Lead-time demand variability **combines** demand noise and supplier lead-time noise: σ = √(L·σd² + d²·σL²).
3. **Order quantity** = economic order quantity (holding at 25% a year, $60 per purchase order).
4. **Simulation**: 365 days per SKU, with negative-binomial (lumpy) demand, random lead times, lost sales when out of stock, and daily review.
5. **Simulation-calibrated safety stock**: the normal-loss formula is only a starting point. Each SKU's safety stock is then bisected until its simulated fill rate just meets its class target, pooled over 20 demand paths **block-bootstrapped (whole weeks) from the SKU's own sales history**. Lead times use common random numbers, so tuning one SKU cannot reshuffle another's. The evaluation run uses a different seed and the true demand process, so the calibration never sees what it is scored on.

## Results (300 SKUs, 35% gross margin)

| Policy | Avg inventory | Fill rate A / B / C | SKUs < 90% fill | Lost margin | **Total annual cost*** |
|---|---|---|---|---|---|
| Rule of thumb (2 wks cover, order 4 wks) | $615k | 84% / 86% / 86% | 107 | $817k | $1,176k |
| Flat 97% fill, ignores lead-time variability | $743k | 95% / 97% / 97% | 9 | $317k | $623k |
| Flat 97% fill, with lead-time variability | $865k | 97% / 97% / 97% | 4 | $193k | $531k |
| Segmented A99/B97/C92 + lead-time variability (normal formula) | $961k | 97.5% / 96.8% / 96.4% | 4 | $127k | $490k |
| **Segmented + simulation-calibrated safety stock** | **$906k** | **98.0%** / 96.7% / 96.4% | 5 | **$121k** | **$469k** |

\*Holding cost + ordering cost + gross margin lost to stockouts.

- The rule of thumb looks lean on inventory but is the most expensive policy: **107 SKUs miss 90% fill**, and lost sales cost $817k of margin. Moving to the segmented policy **cuts total cost by 58% (~$690k a year)**, for about $350k more inventory.
- Ignoring supplier variability is a quiet killer. With the same 97% target, A items only reached 95% until lead-time variability was included.
- The fill-rate formula assumes normally distributed lead-time demand, which undershoots for lumpy items: A items reached 97.5% against a 99% target. C items exceed their target because their economic order quantities are large.
- **Calibrating by simulation fixes the allocation, not just the level.** It raised safety stock on 60% of A items (the lumpy ones the formula under-protects) and cut it on 36% (where a large order quantity already does the job). The A-class safety-stock value fell from $401k to $346k, yet A fill rose to 98.0%, total inventory fell by **$55k** and total cost by **$20k (4%)**. Re-scored on four more evaluation seeds the saving was $30k–58k (6–11%) every time, with A fill up 0.5–0.8 points; SKUs below 90% fill stayed at 2–5 (vs 4–5 before), mostly C items whose 92% target leaves little room.
- **What it still misses:** A items stay just under 99%. One year of history contains few of the bad weeks that drive stockouts, so a bootstrap of it is a little optimistic about the tail. With real data, calibrate on two or more years, or add a margin to the A target.

`reports/reorder_parameters.csv` gives a ready-to-load reorder point, safety stock and order quantity per SKU (from the calibrated policy, with the formula's safety stock alongside for comparison).

## Run it

```bash
pip install -e ".[dev]"
inventory-reorder-policy --skus 300 --gross-margin 0.35          # ~40 s, most of it calibration
inventory-reorder-policy --calibration-paths 0                    # formula-only policies, ~5 s
pytest -q
```

## Taking it further

Feed real sales history from the ERP and actual PO-to-receipt dates for supplier lead times. Re-run monthly. Add MOQ and case-pack rounding, supplier-level joint ordering, and forecast-based (rather than history-based) demand for seasonal items.

## Tech

Python · NumPy · pandas · SciPy (normal loss function) · Monte Carlo simulation · block bootstrap · common random numbers · pytest · GitHub Actions

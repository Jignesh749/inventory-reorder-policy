# Inventory Reorder Policy: Service Level vs Working Capital

Sets **reorder points, safety stock and order quantities for 300 SKUs**, based on each item's value, how lumpy its demand is, and how unreliable its supplier's lead time is. Then it simulates a year of operations to show what each policy really costs.

## The problem

Distributors and retailers tie up most of their working capital in inventory, yet still run out of the items that matter. The common practice is one rule for everything: "reorder at two weeks of cover, order a month's worth". That overstocks slow, cheap items, understocks fast, expensive ones, and ignores the fact that an overseas supplier quoting 35 days sometimes takes 50.

## Approach

1. **ABC–XYZ segmentation**: A/B/C by annual spend (80/15/5%), X/Y/Z by week-to-week demand variability.
2. **Safety stock sized to a fill-rate target** (share of demand served from stock), using the normal loss function, with A items at 99%, B at 97% and C at 92%. Lead-time demand variability **combines** demand noise and supplier lead-time noise: σ = √(L·σd² + d²·σL²).
3. **Order quantity** = economic order quantity (holding at 25% a year, $60 per purchase order).
4. **Simulation**: 365 days per SKU, with negative-binomial (lumpy) demand, random lead times, lost sales when out of stock, and daily review.

## Results (300 SKUs, 35% gross margin)

| Policy | Avg inventory | Fill rate A / B / C | SKUs < 90% fill | Lost margin | **Total annual cost*** |
|---|---|---|---|---|---|
| Rule of thumb (2 wks cover, order 4 wks) | $615k | 84% / 86% / 86% | 107 | $817k | $1,176k |
| Flat 97% fill, ignores lead-time variability | $743k | 95% / 97% / 97% | 9 | $317k | $623k |
| Flat 97% fill, with lead-time variability | $865k | 97% / 97% / 97% | 4 | $193k | $531k |
| **Segmented A99/B97/C92 + lead-time variability** | $961k | 98% / 97% / 96% | 4 | **$127k** | **$490k** |

\*Holding cost + ordering cost + gross margin lost to stockouts.

- The rule of thumb looks lean on inventory but is the most expensive policy: **107 SKUs miss 90% fill**, and lost sales cost $817k of margin. Moving to the segmented policy **cuts total cost by 58% (~$690k a year)**, for about $350k more inventory.
- Ignoring supplier variability is a quiet killer. With the same 97% target, A items only reached 95% until lead-time variability was included.
- The fill-rate formula assumes normally distributed lead-time demand, which undershoots for lumpy items: A items reached 98% against a 99% target. C items exceed their target because their economic order quantities are large. Both are visible in the simulation, so they can be tuned rather than discovered in the warehouse.

`reports/reorder_parameters.csv` gives a ready-to-load reorder point, safety stock and order quantity per SKU.

## Run it

```bash
pip install -e ".[dev]"
inventory-reorder-policy --skus 300 --gross-margin 0.35
pytest -q
```

## Taking it further

Feed real sales history from the ERP and actual PO-to-receipt dates for supplier lead times. Re-run monthly. Add MOQ and case-pack rounding, supplier-level joint ordering, and forecast-based (rather than history-based) demand for seasonal items.

## Tech

Python · NumPy · pandas · SciPy (normal loss function) · Monte Carlo simulation · pytest · GitHub Actions

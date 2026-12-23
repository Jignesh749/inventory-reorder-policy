# Changelog

## 2026-12-23
- Added simulation-calibrated safety stock: per-SKU bisection on fill rate over demand paths block-bootstrapped from history, with common random numbers for lead times. On the evaluation run it cuts inventory by $55k and total annual cost by $20k (4%) while lifting A-item fill from 97.5% to 98.0%; on four further evaluation seeds the saving was 6–11%.
- `simulate()` can replay given demand paths; new `bootstrap_demand()` and `calibrate_by_simulation()`; CLI flag `--calibration-paths`.
- Tests for the bootstrap and for the calibrated policy meeting its targets on its own paths.

## 2026-12-15
- Initial release: ABC–XYZ segmentation, fill-rate safety stock with lead-time variability, EOQ, and (s, Q) simulation of four policies.

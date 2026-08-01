# Parameter sensitivity — dengue 4-serotype ABM

## What this document is

A 1D per-parameter sensitivity study of `laser-dengue`. Each science
parameter is perturbed by ±30% around its tabled baseline (holding the
others fixed), and six outcome metrics are recorded per run. Three
stochastic seeds per (parameter, delta) cell reduce single-seed noise.

**Purpose**: identify which parameters materially move each outcome, so
users know which knobs to turn to redirect the model. This is NOT a
calibration; the baseline parameters were chosen from published
dengue literature and are not fit to any particular dataset.

## Setup

- **Model**: `laser_dengue.run_model` with `YEARS=20`, `GRID_M=GRID_N=5`.
- **Perturbation**: ±30% linear, applied to one parameter at a time.
- **Seeds per cell**: 3.
- **Total runs**: 6 science parameters × 2 deltas × 3 seeds + 3
  baseline seeds = 39.
- **Excluded from sweep**:
  - `GRID_M`, `GRID_N`, `YEARS`, `SEED` — experimental setup.
  - `CBR`, `CDR` — demographic setup (affects magnitude of the
    susceptible refill but not the qualitative rotation story).
  - `BACKGROUND_PERIOD`, `BACKGROUND_COUNT` — numerical hack that
    prevents stochastic extinction; not a scientific parameter.

## Metrics

| metric | what it captures |
| --- | --- |
| `rotation_transitions` | Number of times the dominant serotype switches, measured on annual-averaged per-serotype incidence. Zero = one serotype wins and stays; high = the "serotype rotation" story holds. |
| `coexistence_year_fraction` | Fraction of simulation years in which all four serotypes had non-zero incidence. |
| `secondary_fraction_final_5y` | Share of new infections that are secondary (heterotypic) in the last 5 years. |
| `endemic_prevalence_final` | `I / N` at the final tick. |
| `final_superimmune_fraction` | Fraction of the final-alive population that has all four serotypes in their history (bitmask = 0b1111). |
| `N_final` | Final total population; sanity check. |

## Results

### Tornado charts

Each bar spans the outcome value at −30% and +30% for one parameter;
longer bars are more load-bearing. Baseline marked in crimson.

![rotation transitions — tornado](figures/tornado_rotation_transitions.png)

![coexistence fraction — tornado](figures/tornado_coexistence_year_fraction.png)

![secondary fraction — tornado](figures/tornado_secondary_fraction_final_5y.png)

![endemic prevalence — tornado](figures/tornado_endemic_prevalence_final.png)

![superimmune fraction — tornado](figures/tornado_final_superimmune_fraction.png)

![final population — tornado](figures/tornado_N_final.png)

### Summary table

<!-- TABLE_START — filled in by hand from summary.csv once the sweep completes -->
<!-- TABLE_END -->

### Per-parameter interpretation

<!-- INTERP_START — filled in by hand once the sweep completes -->
<!-- INTERP_END -->

## Caveats and limitations

- **1D only.** This sweep doesn't cover interactions between parameters.
- **±30% linear.** All parameters swept on the same scale. `PHI_ADE`
  and `CROSS_IMMUNITY_DAYS` could plausibly move things much more at
  wider windows.
- **Fixed sim length.** 20-year runs; some rotation dynamics stabilize
  later. A longer sweep is a follow-up.
- **Not calibrated.** Baseline values from literature, not fit.

## Reproducing the sweep

```bash
python -m sensitivity.sensitivity --years 20 --seeds 3 --workers 1
python -m sensitivity.make_tornado
```

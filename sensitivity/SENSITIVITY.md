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

![mean prevalence (last 5y) — tornado](figures/tornado_mean_prevalence_last_5y.png)

![superimmune fraction — tornado](figures/tornado_final_superimmune_fraction.png)

![final population — tornado](figures/tornado_N_final.png)

### Summary table

<!-- TABLE_START -->

Per-cell means over seeds. Baseline in bold. See `figures/summary.csv` for the raw values.

| metric | baseline | R0_PRIMARY | PHI_ADE | EXP_SCALE_DAYS | INF_SCALE_DAYS | CROSS_IMMUNITY_DAYS | SEASONALITY_AMP |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| rotation transitions (over 20 yr)     | **13.7** | 13.3 → 13.7 | 11.3 → 13.3 | 12.3 → 14.3 | 13.0 → 14.0 | 14.0 → 13.3 | 15.7 → 13.7 |
| coexistence fraction (all 4 serotypes) | **0.35** | 0.32 → 0.28 | 0.28 → 0.37 | 0.23 → 0.35 | 0.30 → 0.33 | 0.30 → 0.18 | 0.22 → 0.30 |
| secondary fraction (last 5 yr)        | **0.79** | 0.73 → 0.72 | 0.79 → 0.78 | 0.73 → 0.77 | 0.75 → 0.74 | 0.78 → 0.74 | 0.73 → 0.77 |
| mean prevalence (last 5 yr, I/N)      | **0.040 %** | 0.051 → 0.074 % | 0.043 → 0.064 % | 0.038 → 0.043 % | 0.045 → 0.068 % | 0.053 → 0.060 % | 0.063 → 0.056 % |
| superimmune fraction (4/4 history)    | **0.37** | 0.22 → 0.51 | 0.30 → 0.47 | 0.36 → 0.39 | 0.36 → 0.41 | 0.43 → 0.35 | 0.34 → 0.39 |
| final population                      | **237 322** | inert       | inert       | inert       | inert       | inert       | inert       |

<!-- TABLE_END -->

### Per-parameter interpretation

<!-- INTERP_START -->

The strongest finding is a *negative* one: **serotype rotation itself is a robust attractor** of the parameter space. Across every ±30% perturbation, the count of dominant-serotype transitions stays inside a narrow ~11–16 band (baseline 13.7), and the fraction of infections that are secondary (heterotypic) stays inside 0.72–0.79. The model does not need parameter tuning to reproduce the qualitative "rotation with ADE-boosted secondaries" story.

Where the parameters *do* separate is in **who ends up immune** and **how much circulation there is** at any given time.

**Load-bearing parameters:**

- **`R0_PRIMARY`** — the largest overall lever. Moves the superimmune fraction the most (0.22 → 0.51): higher primary R0 means more people ever exposed to each serotype, so more saturate their history bitmask to `0b1111`. Mean prevalence rises (0.051 → 0.074 %) as expected — more transmission means more people are actively infectious in the endemic phase.

- **`PHI_ADE`** — the ADE transmission multiplier. Moves the superimmune fraction (0.30 → 0.47) and mean prevalence (0.043 → 0.064 %). This is the master knob for the *secondary-wave amplitude* — bigger φ means each later wave (dominated by secondary infections) infects more people, so more end up superimmune faster.

- **`CROSS_IMMUNITY_DAYS`** — the coexistence knob. Longer cross-protection (→ 260 days) drops the all-4-serotype coexistence fraction from 0.30 to 0.18: one serotype's wave suppresses the others for longer, letting it dominate solo. Shorter cross-protection is the opposite. This is the parameter that shapes *how rotation feels* — bursty vs blended.

**Moderate influence:**

- **`INF_SCALE_DAYS`** — moves mean prevalence 0.045 → 0.068 %. The infectious period is already short (5 days) and rotation dynamics operate on year-scale cycles, but longer viremia does mean more agents infectious at any given time.

- **`SEASONALITY_AMP`** — small effects on coexistence and secondary fraction. Amplitude of the annual sine doesn't much change *whether* rotation happens; it changes the amplitude of each individual wave.

- **`EXP_SCALE_DAYS`** — moves the coexistence fraction (0.23 → 0.35) but is otherwise near-inert; a timing delay rather than a rate parameter.

**Take-away.** The rotation dynamic is not fragile — it emerges from the *structure* of the model (per-agent history × ADE × cross-immunity × waning), not from a lucky choice of numbers. Where a modeler using this framework should be careful is in claiming things about specific *rates* of rotation, or the balance between endemic and epidemic circulation: those depend strongly on `PHI_ADE`, `R0_PRIMARY`, and `CROSS_IMMUNITY_DAYS`, none of which are calibrated here.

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

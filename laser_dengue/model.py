"""Dengue 4-serotype ABM — spatial 5×5 grid + vital dynamics.

Per-agent state:
- ``history`` (uint8): bitmask of past serotype exposures (bit k = had DENVk+1).
- ``current_st`` (int8): serotype currently active in E or I (-1 if none).
- ``is_secondary`` (uint8): 1 if this infection is at least the second
  distinct-serotype exposure for this host.

Transmission dynamics (per serotype k):

    λ_k(t) = β · seas(t) · (IPrim_k + φ · ISec_k) / N

Once infected with DENV-k, an agent goes E → I → R. In R, they enjoy
short-term cross-protection to all four serotypes (~``CROSS_IMMUNITY_DAYS``).
When cross-protection wanes, they return to S — but their history mask
now permanently excludes them from being infected by DENV-k. Four
exposures → superimmune.

Public API:

    run_model(overrides=None, verbose=False) -> dict
    metrics(result) -> dict
    DEFAULTS: dict
"""

from __future__ import annotations

import time

import numpy as np
from laser.core import PropertySet
from laser.core.demographics import AliasedDistribution
from laser.core.utils import grid
from laser.generic.model import Model
from laser.generic.utils import ValuesMap
from laser.generic.vitaldynamics import BirthsByCBR

from .components import (
    NUM_SEROTYPES,
    DengueExposed,
    DengueInfectious,
    DengueSerotypeAwareMortality,
    DengueTracker,
    DengueTransmission,
    DengueWaning,
    SerotypeImportation,
)

# Baseline parameters — see README.md for citations.
# NOT calibrated to any specific dataset.
DEFAULTS: dict = {
    # Grid + demographics.
    "GRID_M": 5,
    "GRID_N": 5,
    "YEARS": 40,
    "SEED": 20260710,
    # Natural history (days).
    "EXP_SCALE_DAYS": 5.0,  # E period (incubation).
    "INF_SCALE_DAYS": 5.0,  # I period (viremic).
    "CROSS_IMMUNITY_DAYS": 200.0,  # cross-serotype protection duration.
    # Transmission.
    "R0_PRIMARY": 2.5,  # per Wearing-Rohani 2006.
    "PHI_ADE": 2.0,  # ADE multiplier for secondary infections; Ferguson 1999.
    "SEASONALITY_AMP": 0.35,  # annual sinusoid amplitude.
    # Importation (prevents stochastic extinction in closed sim).
    "BACKGROUND_PERIOD": 90,  # days between background importations.
    "BACKGROUND_COUNT": 3,  # cases per import event (random serotype).
    # Vital dynamics.
    "CBR": 22.0,
    "CDR": 8.0,
}


def _population_fn(i: int, j: int, gm: int, gn: int) -> int:
    ci, cj = gm // 2, gn // 2
    d = abs(i - ci) + abs(j - cj)
    if d == 0:
        return 40_000
    if d == 1:
        return 15_000
    return 4_000


def _seasonality(nticks: int, amp: float) -> np.ndarray:
    t = np.arange(nticks + 1)
    return (1.0 + amp * np.sin(2 * np.pi * t / 365.0 - np.pi / 2)).astype(np.float32)


def _urban_ring_nodeids(gm: int, gn: int) -> list[int]:
    ci, cj = gm // 2, gn // 2
    ids = []
    for i in range(gm):
        for j in range(gn):
            if abs(i - ci) + abs(j - cj) <= 1:
                ids.append(i * gn + j)
    return ids


def run_model(overrides: dict | None = None, verbose: bool = False) -> dict:
    """Run the dengue 4-serotype ABM.

    Args:
        overrides: Mapping of parameter names to override values. Any key
            from DEFAULTS may be overridden; unknown keys raise KeyError.
        verbose: Print a compact header and wall-clock timing.

    Returns:
        dict with keys ``model`` (the fit laser-generic Model),
        ``params`` (the resolved parameter set), and ``urban_nids``
        (list of urban patch ids).
    """
    p = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in p:
            raise KeyError(f"unknown parameter: {k!r}. Known: {sorted(p)}")
        p[k] = v

    nticks = int(p["YEARS"]) * 365
    beta = p["R0_PRIMARY"] / p["INF_SCALE_DAYS"]

    scenario = grid(
        M=int(p["GRID_M"]),
        N=int(p["GRID_N"]),
        node_size_degs=0.1,
        population_fn=lambda i, j: _population_fn(i, j, int(p["GRID_M"]), int(p["GRID_N"])),
    )
    n_nodes = len(scenario)
    ci, cj = int(p["GRID_M"]) // 2, int(p["GRID_N"]) // 2
    center_nid = ci * int(p["GRID_N"]) + cj

    # Staggered serotype introductions in the urban center over year 1.
    import_schedule = {30: (0, 20), 120: (1, 20), 210: (2, 20), 300: (3, 20)}

    birthrates = ValuesMap.from_scalar(p["CBR"], nticks=nticks, nnodes=n_nodes)
    mortalityrates = ValuesMap.from_scalar(p["CDR"], nticks=nticks, nnodes=n_nodes)
    rate_const = 365 * ((1 + p["CBR"] / 1000) ** (1 / 365) - 1)
    pyramid = AliasedDistribution(1000.0 * np.exp(-rate_const * np.arange(89)))

    params = PropertySet(
        {
            "nticks": nticks,
            "beta": beta,
            "seed": int(p["SEED"]),
            "inf_mean": p["INF_SCALE_DAYS"],
            "capacity_safety_factor": 3.0,
        }
    )
    per_serotype_states = []
    for k in range(NUM_SEROTYPES):
        per_serotype_states += [f"E{k}", f"I{k}", f"IPrim{k}", f"ISec{k}"]

    model = Model(
        scenario,
        params,
        birthrates=birthrates,
        name="dengue_spatial",
        skip_capacity=False,
        additional_states=per_serotype_states,
    )
    seas = _seasonality(nticks, p["SEASONALITY_AMP"])

    model.components = [
        DengueTracker(model),
        DengueTransmission(
            model,
            beta=beta,
            exp_scale_days=p["EXP_SCALE_DAYS"],
            inf_scale_days=p["INF_SCALE_DAYS"],
            phi_ade=p["PHI_ADE"],
            cross_immunity_scale_days=p["CROSS_IMMUNITY_DAYS"],
            seasonality=seas,
        ),
        DengueExposed(model),
        DengueInfectious(model, cross_immunity_scale_days=p["CROSS_IMMUNITY_DAYS"]),
        DengueWaning(model),
        SerotypeImportation(
            model,
            schedule=import_schedule,
            background_period=int(p["BACKGROUND_PERIOD"]),
            background_count=int(p["BACKGROUND_COUNT"]),
        ),
        BirthsByCBR(model, birthrates=birthrates.values, pyramid=pyramid, track=False),
        DengueSerotypeAwareMortality(model, mortalityrates=mortalityrates.values),
    ]

    if verbose:
        print(
            f"[dengue] R0={p['R0_PRIMARY']} φ_ADE={p['PHI_ADE']} "
            f"grid={p['GRID_M']}×{p['GRID_N']} years={p['YEARS']}"
        )
    t0 = time.time()
    model.run(label="dengue")
    if verbose:
        print(f"[dengue] wall clock: {time.time() - t0:.1f}s")

    return {
        "model": model,
        "params": p,
        "center_nid": center_nid,
        "urban_nids": _urban_ring_nodeids(int(p["GRID_M"]), int(p["GRID_N"])),
    }


def metrics(result: dict) -> dict:
    """Extract summary metrics used by the sensitivity harness.

    Metrics:
      * ``rotation_transitions``: number of times the dominant serotype
        switches across the run. Zero = one serotype takes over and
        stays; higher = the "serotype rotation" story holds. Measured
        on annual-averaged per-serotype incidence.
      * ``coexistence_year_fraction``: fraction of simulation years in
        which all four serotypes had non-zero incidence.
      * ``secondary_fraction_final_5y``: share of new infections that
        are secondary (heterotypic) in the last 5 years.
      * ``mean_prevalence_last_5y``: mean I / N averaged over the last
        5 years of the run. Replaced the earlier instantaneous
        `endemic_prevalence_final` metric, which at the ~30-agent
        endemic level was dominated by whether the final tick fell
        inside or between rotation waves rather than by any
        parameter's effect.
      * ``final_superimmune_fraction``: fraction of the final-alive
        population that has been infected with all 4 serotypes
        (history bitmask = 0b1111).
      * ``N_final``: final total population.
    """
    model = result["model"]
    nticks = model.params.nticks
    years = nticks // 365

    per_st_newI = np.array(
        [getattr(model.nodes, f"newI{k}").sum(axis=1) for k in range(NUM_SEROTYPES)]
    )
    # Annual sums per serotype.
    annual = np.zeros((NUM_SEROTYPES, years), dtype=np.int64)
    for k in range(NUM_SEROTYPES):
        for y in range(years):
            annual[k, y] = int(per_st_newI[k, y * 365 : (y + 1) * 365].sum())

    dominant = np.argmax(annual, axis=0)  # shape (years,)
    # Ignore year 0 (introduction phase); count transitions from year 1 on.
    rotation_transitions = int(np.sum(np.diff(dominant[1:]) != 0)) if years > 2 else 0

    all_positive = np.all(annual > 0, axis=0)
    coexistence_year_fraction = float(np.mean(all_positive))

    # Secondary fraction in the last 5 years.
    per_st_prim = np.array(
        [getattr(model.nodes, f"IPrim{k}").sum(axis=1) for k in range(NUM_SEROTYPES)]
    ).sum(axis=0)
    per_st_sec = np.array(
        [getattr(model.nodes, f"ISec{k}").sum(axis=1) for k in range(NUM_SEROTYPES)]
    ).sum(axis=0)
    last = min(5 * 365, nticks)
    p_stock = float(per_st_prim[-last:].sum())
    s_stock = float(per_st_sec[-last:].sum())
    total_stock = max(1.0, p_stock + s_stock)
    secondary_fraction_final_5y = s_stock / total_stock

    S = model.nodes.S.sum(axis=1)
    E = model.nodes.E.sum(axis=1)
    I_ = model.nodes.I.sum(axis=1)
    R = model.nodes.R.sum(axis=1)
    N = S + E + I_ + R
    # Mean over the last 5 years: smooths out where the final tick
    # happens to fall in a rotation cycle (between waves I/N drops
    # near zero, mid-wave it spikes; the instantaneous value at
    # nticks-1 is dominated by that timing, not by parameter effects).
    last = min(5 * 365, nticks)
    mean_prevalence_last_5y = float((I_[-last:] / np.maximum(1, N[-last:])).mean())

    # Superimmune fraction — living hosts that have been exposed to all 4 serotypes.
    from laser.generic.shared import State  # noqa: PLC0415 — laser import chain

    state = model.people.state
    history = model.people.history
    alive_hist = history[state != State.DECEASED.value]
    if len(alive_hist) == 0:
        final_superimmune_fraction = 0.0
    else:
        counts = np.array([bin(int(h)).count("1") for h in alive_hist])
        final_superimmune_fraction = float(np.mean(counts == NUM_SEROTYPES))

    return {
        "rotation_transitions": rotation_transitions,
        "coexistence_year_fraction": coexistence_year_fraction,
        "secondary_fraction_final_5y": secondary_fraction_final_5y,
        "mean_prevalence_last_5y": mean_prevalence_last_5y,
        "final_superimmune_fraction": final_superimmune_fraction,
        "N_final": int(N[-1]),
    }


def _cli(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Run the dengue 4-serotype ABM.")
    ap.add_argument("--years", type=int, default=DEFAULTS["YEARS"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["SEED"])
    ns = ap.parse_args(argv)
    result = run_model({"YEARS": ns.years, "SEED": ns.seed}, verbose=True)
    print(f"[dengue] metrics: {metrics(result)}")


if __name__ == "__main__":
    _cli()

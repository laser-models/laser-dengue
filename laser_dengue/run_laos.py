"""Dengue 4-serotype ADE on real Laos geography (admin-1: 18 provinces + Vientiane Prefecture).

Total ~7.27M population (2020 census). Vientiane Prefecture is the
capital (~1M).

Boundaries and 2020 population raster come from the laser-init
microservices (GADM + WorldPop). This module ships a cached copy of
those responses under ``laser_dengue/data/laos/`` so the runner works
fully offline; the cache is refreshed automatically by
``_laser_init.load_real_scenario`` if the files are missing.

Why Laos: all 4 DENV serotypes cocirculate; multi-year rotation
cycles are well-documented in the Greater Mekong Subregion (Wangdi et
al 2019). The central-south Mekong corridor
(Vientiane → Savannakhét → Champasak) is the highest-burden zone;
northern mountainous provinces are lower burden but not free of
transmission. Real spatial heterogeneity — a good showcase for the
per-agent-history + ADE + gravity-metapopulation dynamics beyond the
5×5 grid. Not calibrated to Laos-specific case data.

Seeds are staggered across four Mekong-corridor provinces in year 1,
matching the historical pattern in which each serotype tends to
enter via a different border crossing / trade route.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from laser.core import PropertySet
from laser.core.demographics import AliasedDistribution
from laser.generic.model import Model
from laser.generic.utils import ValuesMap
from laser.generic.vitaldynamics import BirthsByCBR

from ._laser_init import load_real_scenario
from .components import (
    NUM_SEROTYPES,
    DengueEULACompressor,
    DengueExposed,
    DengueInfectious,
    DengueSerologyInit,
    DengueSerotypeAwareMortality,
    DengueTracker,
    DengueTransmission,
    DengueWaning,
    SerotypeImportation,
)

DEFAULTS: dict = {
    "YEARS": 20,
    "SEED": 20260714,
    # Natural history (days).
    "EXP_SCALE_DAYS": 5.0,
    "INF_SCALE_DAYS": 5.0,
    "CROSS_IMMUNITY_DAYS": 200.0,
    # Transmission.
    "R0_PRIMARY": 2.5,
    "PHI_ADE": 2.0,
    "SEASONALITY_AMP": 0.35,
    # Importation.
    "BACKGROUND_PERIOD": 90,
    "BACKGROUND_COUNT": 5,
    # Laos demographics (World Bank 2020).
    "CBR": 24.0,
    "CDR": 7.0,
    # Serotype seed schedule. Each entry: (province name, DENV index 0..3, day).
    "SEED_SCHEDULE": (
        ("Vientiane [prefecture]", 0, 30),
        ("Savannakhét", 1, 120),
        ("Champasak", 2, 210),
        ("Louangphrabang", 3, 300),
    ),
    "SEEDS_PER_INTRODUCTION": 40,
}

_DATA_DIR = Path(__file__).parent / "data" / "laos"


def _seasonality(nticks: int, amp: float) -> np.ndarray:
    t = np.arange(nticks + 1)
    return (1.0 + amp * np.sin(2 * np.pi * t / 365.0 - np.pi / 2)).astype(np.float32)


def _build_scenario(schedule_spec, seeds_per_intro: int):
    gdf = load_real_scenario("LAO", level=1, year=2020, cache_dir=_DATA_DIR)
    if seeds_per_intro < 0:
        raise ValueError(f"SEEDS_PER_INTRODUCTION must be non-negative, got {seeds_per_intro}")
    import_schedule: dict[int, tuple[int, int]] = {}
    unknown: list[str] = []
    duplicate_ticks: list[int] = []
    for pname, k, tick in schedule_spec:
        matches = gdf.loc[gdf.name == pname]
        if len(matches) == 0:
            unknown.append(pname)
            continue
        tick_i = int(tick)
        if tick_i in import_schedule:
            duplicate_ticks.append(tick_i)
        import_schedule[tick_i] = (int(k), int(seeds_per_intro))
    if unknown:
        raise ValueError(
            f"SEED_SCHEDULE references province(s) not in Laos admin-1: {unknown}. "
            f"Available: {sorted(gdf.name.tolist())}"
        )
    if duplicate_ticks:
        # `SerotypeImportation` reads a dict keyed by tick, so two entries on
        # the same day would silently overwrite one another and drop an
        # intended introduction. Fail loudly instead.
        raise ValueError(
            f"SEED_SCHEDULE has duplicate tick(s) {sorted(set(duplicate_ticks))}; "
            f"each tick may appear at most once."
        )
    return gdf, import_schedule


def run_laos(overrides: dict | None = None, verbose: bool = False) -> dict:
    """Run the dengue 4-serotype ADE model on Laos admin-1 geography.

    Args:
        overrides: Mapping of parameter names to override values. Any
            key from DEFAULTS may be overridden; unknown keys raise
            KeyError.
        verbose: Print a compact header and wall-clock timing.

    Returns:
        Dict with keys ``model`` (the fit laser-generic Model),
        ``params`` (resolved parameters), and ``scenario`` (the
        GeoDataFrame with per-province data).
    """
    p = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in p:
            raise KeyError(f"unknown parameter: {k!r}. Known: {sorted(p)}")
        p[k] = v

    nticks = int(p["YEARS"]) * 365
    beta = p["R0_PRIMARY"] / p["INF_SCALE_DAYS"]

    scenario, import_schedule = _build_scenario(
        p["SEED_SCHEDULE"], int(p["SEEDS_PER_INTRODUCTION"])
    )
    n_nodes = len(scenario)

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
            "capacity_safety_factor": 2.5,
        }
    )
    per_serotype_states = []
    for k in range(NUM_SEROTYPES):
        per_serotype_states += [f"E{k}", f"I{k}", f"IPrim{k}", f"ISec{k}"]

    model = Model(
        scenario,
        params,
        birthrates=birthrates,
        name="dengue_laos",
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
        DengueEULACompressor(model, compression_interval_days=30),
        SerotypeImportation(
            model,
            schedule=import_schedule,
            background_period=int(p["BACKGROUND_PERIOD"]),
            background_count=int(p["BACKGROUND_COUNT"]),
        ),
        # BirthsByCBR must come BEFORE DengueSerologyInit — the former's
        # track=True populates people.dob from the pyramid, which the
        # latter uses to age-stratify the initial-serology assignment.
        BirthsByCBR(model, birthrates=birthrates.values, pyramid=pyramid, track=True),
        DengueSerologyInit(model, cross_immunity_scale_days=p["CROSS_IMMUNITY_DAYS"]),
        DengueSerotypeAwareMortality(model, mortalityrates=mortalityrates.values),
    ]

    if verbose:
        print(
            f"[dengue Laos] {n_nodes} provinces, N₀={int(scenario.population.sum()):,}, "
            f"introducing {len(import_schedule)} serotypes across the Mekong corridor"
        )
    t0 = time.time()
    model.run(label="dengue_laos")
    if verbose:
        print(f"[dengue Laos] wall clock: {time.time() - t0:.1f}s")

    return {"model": model, "params": p, "scenario": scenario}


def _cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the dengue ADE model on Laos admin-1.")
    ap.add_argument("--years", type=int, default=DEFAULTS["YEARS"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["SEED"])
    ap.add_argument("--out", type=Path, default=Path("out_dengue_laos.png"))
    ns = ap.parse_args(argv)
    result = run_laos({"YEARS": ns.years, "SEED": ns.seed}, verbose=True)
    from .plots_laos import save_summary_figure

    save_summary_figure(result, ns.out)
    print(f"[dengue Laos] figure -> {ns.out}")


if __name__ == "__main__":
    _cli()

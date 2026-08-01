"""Sensitivity harness for the dengue 4-serotype ABM.

Runs 1D perturbations (±30%) of each science parameter, holding the
others fixed, and records six outcome metrics per run. Averages over
N_SEEDS stochastic replicates per (param, delta) cell.

Not calibrated. The intent is to identify which parameters materially
move which outcome.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SCIENCE_PARAMS: list[str] = [
    "R0_PRIMARY",
    "PHI_ADE",
    "EXP_SCALE_DAYS",
    "INF_SCALE_DAYS",
    "CROSS_IMMUNITY_DAYS",
    "SEASONALITY_AMP",
]

DELTAS: list[float] = [-0.30, +0.30]


def _run_one(job: dict) -> dict:
    from laser_dengue import metrics, run_model  # noqa: PLC0415

    result = run_model(job["overrides"], verbose=False)
    return {
        "label": job["label"],
        "param": job["param"],
        "delta": job["delta"],
        "seed_idx": job["seed_idx"],
        "overrides": job["overrides"],
        "metrics": metrics(result),
    }


def _plan(years: int, n_seeds: int, base_seed: int) -> list[dict]:
    from laser_dengue import DEFAULTS  # noqa: PLC0415

    jobs: list[dict] = []
    for s in range(n_seeds):
        jobs.append(
            {
                "label": f"baseline/seed{s}",
                "param": "__baseline__",
                "delta": 0.0,
                "seed_idx": s,
                "overrides": {"YEARS": years, "SEED": base_seed + s},
            }
        )
    for param in SCIENCE_PARAMS:
        base = DEFAULTS[param]
        for delta in DELTAS:
            for s in range(n_seeds):
                jobs.append(
                    {
                        "label": f"{param}{delta:+.0%}/seed{s}",
                        "param": param,
                        "delta": delta,
                        "seed_idx": s,
                        "overrides": {
                            "YEARS": years,
                            "SEED": base_seed + s,
                            param: base * (1.0 + delta),
                        },
                    }
                )
    return jobs


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description="Run the dengue sensitivity sweep.")
    ap.add_argument("--years", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--base-seed", type=int, default=20260710)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "sensitivity.json",
    )
    ns = ap.parse_args(argv)

    jobs = _plan(ns.years, ns.seeds, ns.base_seed)
    total = len(jobs)
    print(
        f"[sensitivity] {total} runs "
        f"({len(SCIENCE_PARAMS)} params × {len(DELTAS)} deltas × {ns.seeds} seeds "
        f"+ {ns.seeds} baseline), workers={ns.workers}, years={ns.years}",
        flush=True,
    )

    t0 = time.time()
    results: list[dict] = []
    done = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=ns.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            done += 1
            print(f"[sensitivity] {done:3d}/{total}  {r['label']}", flush=True)

    payload = {
        "years": ns.years,
        "seeds": ns.seeds,
        "base_seed": ns.base_seed,
        "science_params": SCIENCE_PARAMS,
        "deltas": DELTAS,
        "wall_time_s": time.time() - t0,
        "results": results,
    }
    ns.out.parent.mkdir(parents=True, exist_ok=True)
    ns.out.write_text(json.dumps(payload, indent=2))
    print(f"[sensitivity] wrote {ns.out}  wall={payload['wall_time_s']:.0f}s", flush=True)
    return ns.out


if __name__ == "__main__":
    main()

"""Render tornado charts + a summary table from sensitivity.json.

For each outcome metric, plot one horizontal bar per science parameter
showing the range induced by the ±30% perturbation (mean over seeds
per cell). Parameters that don't move the metric appear as short bars;
load-bearing parameters as long ones. Reference line = baseline mean.

Also writes a compact CSV summary keyed by (metric, param).

Usage:
    python sensitivity/make_tornado.py \\
        --in sensitivity/sensitivity.json \\
        --out-dir sensitivity/figures
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Metrics we plot.
METRICS: dict[str, dict] = {
    "rotation_transitions": {
        "label": "Dominant-serotype transitions over the run",
        "unit": "transitions",
    },
    "coexistence_year_fraction": {
        "label": "Fraction of years with all 4 serotypes circulating",
        "unit": "",
    },
    "secondary_fraction_final_5y": {
        "label": "Secondary-infection fraction in last 5 years",
        "unit": "",
    },
    "endemic_prevalence_final": {
        "label": "Endemic active-dengue prevalence at end of run",
        "unit": "",
    },
    "final_superimmune_fraction": {
        "label": "Living hosts with all 4 serotypes in history",
        "unit": "",
    },
    "N_final": {"label": "Final total population", "unit": "agents"},
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _cells(results: list[dict]) -> dict:
    """Group by (param, delta, metric) -> list of seed values (baseline treated as delta=0)."""
    cells: dict = defaultdict(list)
    for r in results:
        for metric, value in r["metrics"].items():
            cells[(r["param"], r["delta"], metric)].append(value)
    return cells


def _agg(cells: dict, param: str, delta: float, metric: str) -> float:
    """Mean across seeds. `None` (reservoir never dominates) -> +inf sentinel."""
    values = cells[(param, delta, metric)]
    clean = [v for v in values if v is not None]
    if not clean:
        return float("inf")
    return float(np.mean(clean))


def _plot_tornado(
    cells: dict,
    metric: str,
    label: str,
    unit: str,
    science_params: list[str],
    out_path: Path,
) -> dict:
    baseline = _agg(cells, "__baseline__", 0.0, metric)
    entries = []
    for param in science_params:
        low = _agg(cells, param, -0.30, metric)
        high = _agg(cells, param, +0.30, metric)
        entries.append((param, low, high))
    # Sort by spread (|high - low|) descending. `inf` values fall to the bottom.
    entries.sort(
        key=lambda e: -abs(e[2] - e[1]) if (np.isfinite(e[1]) and np.isfinite(e[2])) else -1
    )
    params = [e[0] for e in entries]
    lows = np.array([e[1] for e in entries])
    highs = np.array([e[2] for e in entries])
    # Draw bars from low to high, centered on the baseline reference line.
    fig, ax = plt.subplots(figsize=(9, 0.55 * max(len(params), 6) + 1.5), dpi=140)
    y = np.arange(len(params))
    ax.barh(y, highs - lows, left=lows, color="#8899aa", edgecolor="black")
    for i, (lo, hi) in enumerate(zip(lows, highs, strict=False)):
        if not np.isfinite(lo) or not np.isfinite(hi):
            ax.text(baseline, i, "  (not reached)", va="center", fontsize=8, color="dimgray")
    ax.axvline(baseline, color="crimson", lw=1.5, label=f"baseline ({baseline:.4g})")
    ax.set_yticks(y)
    ax.set_yticklabels(params)
    ax.invert_yaxis()
    ax.set_xlabel(f"{label} {('(' + unit + ')') if unit else ''}".strip())
    ax.set_title(f"Sensitivity: {label}\n(bars = ±30% perturbation of each parameter)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return {"baseline": baseline, "entries": entries}


def _write_csv(summaries: dict[str, dict], out_path: Path) -> None:
    with out_path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["metric", "param", "value_at_-30%", "baseline", "value_at_+30%", "abs_range"])
        for metric, summary in summaries.items():
            base = summary["baseline"]
            for param, lo, hi in summary["entries"]:
                if np.isfinite(lo) and np.isfinite(hi):
                    r = abs(hi - lo)
                else:
                    r = float("nan")
                w.writerow([metric, param, f"{lo:.6g}", f"{base:.6g}", f"{hi:.6g}", f"{r:.6g}"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-i",
        "--in",
        dest="in_path",
        type=Path,
        default=Path(__file__).parent / "sensitivity.json",
    )
    ap.add_argument("-o", "--out-dir", type=Path, default=Path(__file__).parent / "figures")
    ns = ap.parse_args(argv)

    data = _load(ns.in_path)
    cells = _cells(data["results"])
    science_params: list[str] = data["science_params"]

    ns.out_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict] = {}
    for metric, meta in METRICS.items():
        out_png = ns.out_dir / f"tornado_{metric}.png"
        summaries[metric] = _plot_tornado(
            cells, metric, meta["label"], meta["unit"], science_params, out_png
        )
        print(f"  wrote {out_png}")

    csv_path = ns.out_dir / "summary.csv"
    _write_csv(summaries, csv_path)
    print(f"  wrote {csv_path}")


if __name__ == "__main__":
    main()

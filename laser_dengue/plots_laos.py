"""Plotting utilities for the Laos runner.

Kept separate from ``run_laos`` so importing / running the model
doesn't force matplotlib to be initialised until the caller asks
for a figure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .components import NUM_SEROTYPES

_COLORS = ("#e41a1c", "#377eb8", "#4daf4a", "#984ea3")


def save_summary_figure(result: dict, out_path: Path) -> None:
    """Write a 6-panel summary PNG for a completed Laos run.

    Panels:
      A) Per-serotype aggregate `I` over time (nationwide).
      B) Total population `N` growth over the run.
      C) Per-serotype daily incidence (90-day smoothed, log-y).
      D) Choropleth of cumulative infections per capita at end.
      E) Choropleth of the dominant serotype per province at end.
      F) Host exposure histogram: distribution of ``bin(history).count('1')``
         for living hosts at the final tick.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415 — plot extra

    model = result["model"]
    scenario = result["scenario"]
    p = result["params"]
    nticks = model.params.nticks

    S = model.nodes.S.sum(axis=1)
    E = model.nodes.E.sum(axis=1)
    I_ = model.nodes.I.sum(axis=1)
    R = model.nodes.R.sum(axis=1)
    N = S + E + I_ + R

    per_st_I = np.array([getattr(model.nodes, f"I{k}") for k in range(NUM_SEROTYPES)])
    per_st_newI = np.array([getattr(model.nodes, f"newI{k}") for k in range(NUM_SEROTYPES)])

    x_years = np.arange(nticks + 1) / 365.0
    fig = plt.figure(figsize=(16, 10), dpi=140)

    ax = fig.add_subplot(2, 3, 1)
    for k in range(NUM_SEROTYPES):
        ax.plot(
            x_years,
            per_st_I[k].sum(axis=1),
            color=_COLORS[k],
            label=f"DENV{k + 1}",
            lw=1.2,
        )
    ax.set_xlabel("years")
    ax.set_ylabel("active infections (all provinces)")
    ax.set_title("Per-serotype I — nationwide")
    ax.legend(loc="best", fontsize=8)

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(x_years, N, color="black", label="N")
    ax.set_xlabel("years")
    ax.set_ylabel("total population")
    ax.set_title(f"N growth ({(N[-1] / N[0] - 1) * 100:+.1f}% over {p['YEARS']} yr)")

    ax = fig.add_subplot(2, 3, 3)
    window = 90
    # `mode="valid"` returns len(x) - window + 1 values, one per full window.
    # Sample j corresponds to the window covering input[j : j + window]; plot
    # each smoothed value at the *centre* of its window (offset = (w - 1) // 2)
    # so the series doesn't visually lead the raw incidence by ~window/2 days.
    # We mask any windows that sum to zero — serotypes introduced after the
    # first window is complete otherwise produce log(0) at the head of the
    # trace, which matplotlib silently drops but which leaves a misleading
    # gap. Masking makes the introduction point visually explicit instead.
    offset = (window - 1) // 2
    for k in range(NUM_SEROTYPES):
        ni = per_st_newI[k].sum(axis=1)
        ni_avg = np.convolve(ni, np.ones(window) / window, mode="valid")
        xs = x_years[offset : offset + len(ni_avg)]
        ys = np.where(ni_avg > 0, ni_avg, np.nan)
        ax.plot(xs, ys, color=_COLORS[k], label=f"DENV{k + 1}", lw=1.2)
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
    ax.set_xlabel("years")
    ax.set_ylabel("daily new I (90-d avg)")
    ax.set_title("Serotype rotation (log-y)")
    ax.legend(loc="best", fontsize=8)

    ax = fig.add_subplot(2, 3, 4)
    gdf_plot = scenario.copy()
    cum_ni_per_node = per_st_newI.sum(axis=0).sum(axis=0)
    gdf_plot["cum_ar"] = cum_ni_per_node / scenario.population.values
    gdf_plot.plot(
        column="cum_ar",
        cmap="OrRd",
        legend=True,
        ax=ax,
        edgecolor="black",
        linewidth=0.3,
        legend_kwds={"label": "cum. infections / capita", "shrink": 0.7},
    )
    for _, row in gdf_plot.iterrows():
        c = row.geometry.centroid
        pname = row["name"].replace(" [prefecture]", " Pref.")
        ax.annotate(
            pname,
            (c.x, c.y),
            ha="center",
            fontsize=6,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.8},
        )
    ax.set_title(f"Cumulative infections per capita @ y{p['YEARS']}")
    ax.set_axis_off()

    ax = fig.add_subplot(2, 3, 5)
    end_I_per_st = np.array([per_st_I[k][-1, :] for k in range(NUM_SEROTYPES)])
    dominant = np.argmax(end_I_per_st, axis=0)
    all_zero = end_I_per_st.sum(axis=0) == 0
    gdf_plot = scenario.copy()
    gdf_plot["dom_color"] = [
        _COLORS[d] if not z else "#888888" for d, z in zip(dominant, all_zero, strict=False)
    ]
    gdf_plot.plot(color=gdf_plot["dom_color"], ax=ax, edgecolor="black", linewidth=0.4)
    for _, row in gdf_plot.iterrows():
        c = row.geometry.centroid
        pname = row["name"].replace(" [prefecture]", " Pref.")
        ax.annotate(
            pname,
            (c.x, c.y),
            ha="center",
            fontsize=6,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.8},
        )
    handles = [plt.Rectangle((0, 0), 1, 1, color=_COLORS[k]) for k in range(NUM_SEROTYPES)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#888888"))
    labels = [f"DENV{k + 1}" for k in range(NUM_SEROTYPES)] + ["none"]
    ax.legend(handles, labels, loc="lower left", fontsize=7, title="dominant serotype")
    ax.set_title(f"Dominant DENV serotype per province @ y{p['YEARS']}")
    ax.set_axis_off()

    ax = fig.add_subplot(2, 3, 6)
    from laser.generic.shared import State  # noqa: PLC0415

    history = model.people.history
    alive_hist = history[model.people.state != State.DECEASED.value]
    if len(alive_hist) == 0:
        counts = np.zeros(NUM_SEROTYPES + 1, dtype=np.int64)
    else:
        counts = np.bincount(
            np.array([bin(int(h)).count("1") for h in alive_hist]),
            minlength=NUM_SEROTYPES + 1,
        )
    total = max(int(counts.sum()), 1)
    xs = np.arange(len(counts))
    bars = ax.bar(
        xs,
        counts / total * 100,
        color=["#ccc", "#f4c", "#f80", "#f30", "#800"][: len(counts)],
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in xs])
    ax.set_xlabel("# distinct DENV serotypes in host history")
    ax.set_ylabel("% of living hosts")
    ax.set_title("Host exposure profile at end")
    for bar, c in zip(bars, counts, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{100 * c / total:.1f}%",
            ha="center",
            fontsize=8,
        )

    fig.suptitle(
        f"Dengue 4-serotype ADE · REAL LAOS (admin-1: {model.nodes.count} provinces) · "
        f"N₀={int(N[0]):,} → N={int(N[-1]):,} · {p['YEARS']} yr · φ_ADE={p['PHI_ADE']}",
        fontsize=12,
    )
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

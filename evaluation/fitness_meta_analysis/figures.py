# ╔══════════════════════════════════════════════════════════════════════════════════════╗
# ║  ⠀⠀⠀⠀⣠⠶⡒⠒⢬⡲⣮⠂⣆⣀⠀⠀⠀⠀⠀⠀⢀⣤⣴⣦⣤⡀⠀⠀⠀⠀   MATEUS OLIVEIRA                        ║
# ║  ⠀⠀⠀⣀⣥⠠⣿⠆⠐⣻⣾⣿⣿⢷⡄⠀⠀⠀⠀⢠⡿⠋⠉⠉⠙⢿⡄⠀⠀⠀   m203656@dac.unicamp.edu.br             ║
# ║  ⠀⠀⢘⡵⢋⠄⡙⠒⣤⣄⣉⠙⣿⣗⠑⡄⠀⠀⠀⠘⡇⠀⠀⠀⠀⠈⡇⠀⠀⠀   UNICAMP — Universidade Estadual de     ║
# ║  ⠀⣴⢿⡜⢡⡞⢀⢼⣿⣿⣿⣿⣿⣿⠟⣂⠀⠀⢀⣀⠱⡀⠀⠀⠀⢰⠁⠀⠀⠀               Campinas                     ║
# ║  ⠰⢫⢟⡇⢸⡇⢸⢾⣿⣿⣿⣿⣿⣿⡷⠰⠀⢰⡏⠀⠀⢡⠀⠀⢠⠃⠀⠀⠀⠀   IC — Institute of Computing            ║
# ║  ⢰⠁⣿⢣⣿⠇⢀⣿⣿⡿⠿⠤⣭⣥⣶⡆⠀⠸⣷⣤⣠⡾⠀⢀⡇⠀⠀⠀⠀⠀   Computer Science Department              ║
# ║  ⡞⣰⣧⠟⡝⢸⢸⣿⣥⠖⣴⡆⣤⣬⠉⠀⠀⠀⠈⠉⠉⠀⠀⢸⣇⠀⠀⠀⠀⠀   github.com/oliveiraMats2              ║
# ║  ⠀⡿⡟⢸⡇⠸⡄⢹⣿⢸⣿⣇⡏⠟⣰⣄⠀⠀⠀⠀⠀⠀⠀⠀⠉⠉⠁⠀⠀⠀   linkedin.com/in/mateus-eng            ║
# ║  ⠀⠇⣧⠘⡇⠦⣹⣸⣿⡇⡿⡿⣡⣼⣿⣿⣷⣦⣄⡀⠀⠀⣸⣿⣿⠄⠻⢷⣦⠀                                            ║
# ║  ⠀⢀⠘⣇⢹⡸⣿⣿⣿⢹⢃⣠⣿⣿⣿⣿⣿⣿⣿⣿⣆⠀⠑⠋⠉⠀⠀⠈⣿⣧   UNICAMP · IC · 2026                    ║
# ║  ⠀⢸⣿⡌⠘⢷⣿⣿⡏⢀⣾⣿⣿⣿⣿⣿⣿⢻⣿⣿⣿⡆⠀⠀⠀⠀⠀⠀⣿⡿                                            ║
# ║  ⠀⠈⣿⣿⣦⡌⢿⠏⣰⣿⣿⣿⣿⣿⣿⡿⡏⣼⣿⣿⣿⡇⣄⠀⠀⠀⢀⣼⣿⠇                                            ║
# ║  ⠀⠀⠹⣿⣿⢻⡀⣼⣿⣿⢻⣿⣿⣿⣿⡇⡇⢻⣿⣿⣿⡇⣿⣿⣶⣿⣿⠟⠁⠀                                            ║
# ║  ⠀⠀⠀⢻⣿⣦⡓⢿⣿⣿⡆⣿⣿⣿⣿⢃⣶⡸⣿⣿⣿⡇⠀⠉⠉⠁⠀⠀⠀⠀                                            ║
# ║  ⠀⠀⠀⠈⣿⣿⣿⡆⠀⠀⠀⣿⣿⣿⡟⣼⡿⠁⢹⣿⣿⣷⠀⠀⠀⠀⠀⠀⠀⠀                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════════════╝

"""Figures of the fitness meta-analysis, rebuilt from the stored CSVs alone (PNG 300 dpi + PDF).

Style follows the dataviz reference palette: one categorical slot per series (at most 3 in scatters),
single-hue blue sequential, blue/red diverging with a gray midpoint, hairline solid gridlines.
"""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from evaluation.fitness_meta_analysis.analysis import DOWNSTREAM, GROUP, METRICS, groups

log = logging.getLogger(__name__)
TABLES = ["data", "correlation", "regression", "predictions", "cross_evaluation", "topk_comparison", "overlap", "evolution"]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED, SURFACE = "#898781", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
DOT = {"s": 22, "edgecolors": SURFACE, "linewidths": 1}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": "#0b0b0b",
    "axes.labelcolor": "#52514e", "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "font.size": 8, "axes.titlesize": 9,
    "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=SERIES)})


def _title(fig, text, key):
    fig.suptitle(f"{text}\n" + " / ".join(f"{c}={v}" for c, v in key.items()), fontsize=10)


def _save(fig, out, name, key):
    name = "_".join([name] + [str(v) for v in key.values()]).replace("/", "-").replace(" ", "")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _skip(name, key, why):
    log.warning("figure %s %s skipped: %s", name, key, why)


def _sel(df, key):
    m = np.ones(len(df), bool)
    for c, v in key.items():
        m &= (df[c].isna() if pd.isna(v) else df[c] == v).to_numpy()
    return df[m]


def _heat(ax, m, cmap, vmin, vmax):
    a = m.to_numpy(float)
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.grid(False)
    ax.set_xticks(range(a.shape[1]), m.columns, rotation=45, ha="right")
    ax.set_yticks(range(a.shape[0]), m.index)
    for (r, c), v in np.ndenumerate(a):
        if np.isfinite(v):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="#ffffff" if abs(v) > 0.6 else "#0b0b0b")
    return im


def correlation_heatmaps(d, out):
    for key, g in groups(d["correlation"]):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"wspace": 0.45})
        for ax, col in zip(axes, ["pearson_r", "spearman_rho"]):
            m = g.pivot(index="x", columns="y", values=col).reindex(index=METRICS, columns=METRICS + DOWNSTREAM)
            for c in METRICS:
                m.loc[c, c] = 1.0
            im = _heat(ax, m, DIV, -1, 1)
            ax.set_title(col)
        fig.colorbar(im, ax=axes, shrink=0.7)
        _title(fig, "Correlation: metric x metric and metric x downstream", key)
        _save(fig, out, "correlation", key)


def selection_heatmaps(d, out):
    for table, idx, col, value, title in [("cross_evaluation", "selector", "scorer", "mean_pct_rank",
                                            "Cross-evaluation: Top-K by row metric, mean percentile rank under column metric"),
                                           ("overlap", "a", "b", "jaccard", "Top-K overlap (Jaccard)")]:
        for key, g in groups(d[table]):
            m = g.pivot(index=idx, columns=col, values=value).reindex(index=METRICS + DOWNSTREAM, columns=METRICS + DOWNSTREAM)
            fig, ax = plt.subplots(figsize=(7.5, 6))
            fig.colorbar(_heat(ax, m, SEQ, 0, 1), ax=ax, shrink=0.8)
            ax.set(xlabel=col, ylabel=idx)
            _title(fig, title, key)
            _save(fig, out, table, key)


def scatters(d, out):
    for key, g in groups(d["data"]):
        for t in DOWNSTREAM:
            if g[t].notna().sum() < 3:
                _skip("scatter", key, f"fewer than 3 {t} values")
                continue
            fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
            for ax, m in zip(axes.flat, METRICS):
                ax.scatter(g[m], g[t], color=SERIES[0], **DOT)
                ax.set(xlabel=m, ylabel=t, title=f"Spearman rho = {g[m].corr(g[t], method='spearman'):.2f}")
            _title(fig, f"Metric vs downstream ({t})", key)
            fig.tight_layout()
            _save(fig, out, f"scatter_{t}", key)


def distributions(d, out):
    for key, g in groups(d["data"]):
        fig, axes = plt.subplots(3, 4, figsize=(14, 8))
        for ax, c in zip(axes.flat, METRICS + DOWNSTREAM):
            v = g[c].dropna()
            ax.hist(v, bins=15, color=SERIES[0], edgecolor=SURFACE, linewidth=1) if len(v) else ax.set_title("no data")
            ax.set(xlabel=c, ylabel="count")
        axes.flat[-1].set_visible(False)
        _title(fig, "Distributions", key)
        fig.tight_layout()
        _save(fig, out, "distributions", key)


def regression_figs(d, out):
    reg, pred = d["regression"], d["predictions"]
    if reg.empty:
        return _skip("regression", {}, "no regression rows (groups too small)")
    for key, g in groups(reg):
        p = _sel(pred, key)
        for t, gt in g.groupby("target"):
            models = list(gt[gt.model != "multiple"].sort_values("r2_test", ascending=False).model[:1]) + \
                list(gt.model[gt.model == "multiple"])
            fig, axes = plt.subplots(len(models), 2, figsize=(10, 4 * len(models)), squeeze=False)
            for row, m in zip(axes, models):
                pm = p[(p.target == t) & (p.model == m)]
                for i, (part, pp) in enumerate(pm.groupby("part")):
                    row[0].scatter(pp.y_true, pp.y_pred, color=SERIES[i], label=part, **DOT)
                    row[1].scatter(pp.y_pred, pp.y_true - pp.y_pred, color=SERIES[i], label=part, **DOT)
                lim = [pm[["y_true", "y_pred"]].min().min(), pm[["y_true", "y_pred"]].max().max()]
                row[0].plot(lim, lim, color=MUTED, lw=1)
                row[1].axhline(0, color=MUTED, lw=1)
                row[0].set(title=f"{m}: fit", xlabel=f"{t} (true)", ylabel=f"{t} (predicted)")
                row[1].set(title=f"{m}: residuals", xlabel=f"{t} (predicted)", ylabel="residual")
                row[0].legend()
            _title(fig, f"OLS fit and residuals ({t}): best single metric and multiple", key)
            fig.tight_layout()
            _save(fig, out, f"regression_fit_{t}", key)
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            for ax, c in zip(axes, ["r2_test", "mae_test", "rmse_test"]):
                ax.barh(gt.model, gt[c], height=0.6, color=SERIES[0])
                ax.set(xlabel=c)
                ax.invert_yaxis()
            _title(fig, f"Held-out regression quality ({t})", key)
            fig.tight_layout()
            _save(fig, out, f"regression_bars_{t}", key)


def topk_box(d, out):
    for key, g in groups(d["topk_comparison"]):
        dd = _sel(d["data"], key)
        dd = dd.set_index(dd.cand_id.astype(str))
        for t, gt in g[g.k > 0].groupby("target"):
            vals = [dd.loc[str(m).split(";"), t].dropna().to_numpy(float) for m in gt.members]
            fig, ax = plt.subplots(figsize=(11, 4.5))
            for b in ax.violinplot(vals, showextrema=False)["bodies"]:
                b.set_facecolor(SERIES[0])
                b.set_alpha(0.15)
            ax.boxplot(vals, widths=0.25, medianprops={"color": SERIES[1]}, flierprops={"markeredgecolor": MUTED})
            ax.axhline(dd[t].mean(), color=MUTED, lw=1, label="mean of all candidates")
            ax.set_xticks(range(1, len(vals) + 1), gt.selector, rotation=45, ha="right")
            ax.set(ylabel=t, xlabel=f"Top-{int(gt.k.max())} selected by")
            ax.legend()
            _title(fig, f"Top-K downstream ({t}) per selector", key)
            _save(fig, out, f"topk_{t}", key)


def _front(x, y):
    """Indices of the (min x, max y) Pareto front, sorted by x."""
    best, idx = -np.inf, []
    for i in np.argsort(x, kind="stable"):
        if y[i] > best:
            idx.append(i)
            best = y[i]
    return np.array(idx, int)


def pareto(d, out):
    for key, g in groups(d["data"]):
        costs = [c for c in ["flops", "params", "latency_ms"] if g[[c, "kappa"]].dropna().shape[0] >= 2]
        if not costs:
            _skip("pareto", key, "no (kappa, cost) pairs")
            continue
        fig, axes = plt.subplots(1, len(costs), figsize=(5 * len(costs), 4), squeeze=False)
        for ax, c in zip(axes[0], costs):
            v = g[[c, "kappa"]].dropna().to_numpy(float)
            f = v[_front(v[:, 0], v[:, 1])]
            ax.scatter(v[:, 0], v[:, 1], color=SERIES[0], alpha=0.5, label="candidates", **DOT)
            ax.plot(f[:, 0], f[:, 1], color=SERIES[1], marker="o", ms=5, drawstyle="steps-post", label="Pareto front")
            ax.set(xscale="log" if v[:, 0].min() > 0 else "linear", xlabel=c, ylabel="kappa")
            ax.legend()
        _title(fig, "Pareto fronts (downstream view): kappa vs cost", key)
        fig.tight_layout()
        _save(fig, out, "pareto", key)


def evolution(d, out):
    ev = d["evolution"]
    if ev.empty:
        return _skip("evolution", {}, "no generation data")
    for key, g in groups(ev, ["source"] + GROUP):
        if g.generation.nunique() < 2:
            _skip("evolution", key, "fewer than 2 generations")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(g.generation, g.hv, color=SERIES[0], marker="o", ms=5)
        axes[0].set(xlabel="generation", ylabel="cumulative hypervolume")
        axes[1].bar(g.generation, g.population, width=0.6, color=SERIES[0])
        axes[1].set(xlabel="generation", ylabel="evaluated candidates")
        _title(fig, "HV and population per generation", {k: v for k, v in key.items() if not pd.isna(v)})
        fig.tight_layout()
        src = "metrics" if key["source"] == "metrics" else "_".join(Path(key["source"]).parts[-4:-1])
        _save(fig, out, "evolution", {"source": src, **{k: v for k, v in key.items() if k != "source" and not pd.isna(v)}})


def stages(d, out):
    for key, g in groups(d["data"]):
        g = g.dropna(subset=["stage"])
        cols = [c for c in ["params", "flops", "depth"] if c in g and g[c].notna().any()]
        if g.empty or not cols:
            _skip("stages", key, "no stage (B0..B4) rows")
            continue
        if "depth" not in cols:
            log.info("stages %s: no depth column, plotting params and FLOPs only", key)
        order = sorted(g.stage.unique())
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4), squeeze=False)
        for ax, c in zip(axes[0], cols):
            vals = [g.loc[g.stage == s, c].dropna().to_numpy(float) for s in order]
            ax.boxplot(vals, widths=0.4, medianprops={"color": SERIES[1]})
            ax.plot(range(1, len(order) + 1), [np.median(v) if len(v) else np.nan for v in vals], color=SERIES[0], marker="o", ms=5)
            ax.set_xticks(range(1, len(order) + 1), order)
            ax.set(xlabel="stage", ylabel=c)
        _title(fig, "B0 -> B4 growth", key)
        fig.tight_layout()
        _save(fig, out, "stages", key)


def parent_child(d, out):
    for key, g in groups(d["data"]):
        pc = g.merge(g, left_on="parent_id", right_on="cand_id", suffixes=("", "_parent"))
        if pc.empty:
            _skip("parent_child", key, "no child with its parent in the same group")
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, c in zip(axes, ["kappa", "flops"]):
            ax.scatter(pc[f"{c}_parent"], pc[c], color=SERIES[0], **DOT)
            lim = [pc[[c, f"{c}_parent"]].min().min(), pc[[c, f"{c}_parent"]].max().max()]
            ax.plot(lim, lim, color=MUTED, lw=1)
            ax.set(xlabel=f"parent {c}", ylabel=f"child {c}")
        _title(fig, f"Parent vs child ({len(pc)} pairs, line = no change)", key)
        fig.tight_layout()
        _save(fig, out, "parent_child", key)


def algorithms(d, out):
    keys = [c for c in GROUP if c != "algorithm"]
    for key, g in groups(d["data"], keys):
        algs = sorted(g.algorithm.dropna().unique())
        if len(algs) < 2:
            _skip("algorithms", key, "fewer than 2 algorithms")
            continue
        corr = _sel(d["correlation"], key)
        corr = corr[corr.y == "kappa"] if not corr.empty else corr
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 2.5]})
        axes[0].boxplot([g.loc[g.algorithm == a, "kappa"].dropna() for a in algs], widths=0.4, medianprops={"color": SERIES[1]})
        axes[0].set_xticks(range(1, len(algs) + 1), algs)
        axes[0].set(ylabel="kappa")
        w = 0.8 / len(algs)
        for i, a in enumerate(algs):
            r = corr[corr.algorithm == a].set_index("x").reindex(METRICS).spearman_rho if not corr.empty else pd.Series(np.nan, METRICS)
            axes[1].bar(np.arange(len(METRICS)) + i * w, r, width=w, color=SERIES[i % len(SERIES)], label=a)
        axes[1].set_xticks(np.arange(len(METRICS)) + 0.4 - w / 2, METRICS, rotation=30, ha="right")
        axes[1].axhline(0, color=MUTED, lw=1)
        axes[1].set(ylabel="Spearman rho with kappa")
        axes[1].legend()
        _title(fig, "Algorithm comparison", key)
        fig.tight_layout()
        _save(fig, out, "algorithms", key)


def scaling(d, out):
    for key, g in groups(d["data"], ["dataset", "split"]):
        algs = sorted(g.algorithm.dropna().unique())
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        if g.label_pct.nunique() < 2:
            log.info("scaling %s: single label_pct, label-efficiency panel left empty", key)
            axes[0].set_title("single label_pct: no label scaling")
        for i, a in enumerate(algs):
            ga = g[g.algorithm == a]
            s = ga.groupby("label_pct").kappa.agg(["mean", "max"])
            axes[0].plot(s.index, s["mean"], color=SERIES[i % len(SERIES)], marker="o", ms=5, label=f"{a} mean")
            axes[0].plot(s.index, s["max"], color=SERIES[i % len(SERIES)], ls=":", label=f"{a} best")
            axes[1].scatter(ga.flops, ga.kappa, color=SERIES[i % len(SERIES)], label=a, **DOT)
        axes[0].set(xlabel="label_pct", ylabel="kappa")
        axes[1].set(xlabel="FLOPs", ylabel="kappa", xscale="log" if (g.flops > 0).all() else "linear")
        axes[0].legend()
        axes[1].legend()
        _title(fig, "Scaling: kappa vs label_pct and FLOPs", key)
        fig.tight_layout()
        _save(fig, out, "scaling", key)


def _read(path):
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def make_all(csv_dir, out):
    """Every figure from the CSVs in csv_dir; empty tables only skip the figures that need them."""
    d = {t: _read(csv_dir / f"{t}.csv") for t in TABLES}
    if d["data"].empty or d["correlation"].empty:
        return log.warning("data.csv or correlation.csv empty in %s: no figures", csv_dir)
    for fn in [correlation_heatmaps, selection_heatmaps, scatters, distributions, regression_figs, topk_box, pareto,
               evolution, stages, parent_child, algorithms, scaling]:
        fn(d, out)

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
"""Scatter of metric vs test kappa with the single-regression line; reproducible from models.csv + single_regression.csv."""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARROW = {"max": "↑", "min": "↓"}


def _c(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def _draw(ax, g, row, cfg, ylim):
    m, ds = row["metric"], row["dataset"]
    d = g[[m, "kappa"]].dropna()
    ax.scatter(d[m], d["kappa"], s=12, color="#9ecae1", edgecolor="#6baed6", linewidth=0.4)
    xs = [d[m].min(), d[m].max()]
    ax.plot(xs, [row["slope"] * v + row["intercept"] for v in xs], color="red", lw=1.5)
    ax.set_ylim(ylim)
    arrow = ARROW.get(row["direction"], "")
    pre = "prévia " if cfg.get("preview") else ""
    ax.set_title(f"{pre}{ds} | {m} {arrow} | R² = {_c(row['r2_fit'])}".replace("  ", " "), fontsize=9)
    n = f"N = {row['N']} de {cfg.get('n_total', len(g))}" if cfg.get("preview") else f"N = {row['N']}"
    txt = f"κ = {_c(row['slope'], 3)}·x {'+' if row['intercept'] >= 0 else '-'} {_c(abs(row['intercept']), 3)}\n" \
          f"Pearson r = {_c(row['pearson_r'])}\n{n}"
    if not arrow:
        txt += "\ndirection not verified"
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=7,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.set_xlabel(m)
    ax.set_ylabel("κ (teste)")


def _save(fig, path):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=150)
    plt.close(fig)


def run(df, single_df, cfg, out_dir):
    out = Path(out_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for ds, s in single_df.groupby("dataset"):
        g = df[df["dataset"] == ds]
        lo, hi = g["kappa"].min(), g["kappa"].max()
        ylim = (lo - 0.05 * (hi - lo + 1e-9), hi + 0.05 * (hi - lo + 1e-9))
        for _, row in s.iterrows():
            fig, ax = plt.subplots(figsize=(5, 4))
            _draw(ax, g, row, cfg, ylim)
            _save(fig, out / f"{ds}_{row['metric']}")
        c = min(4, len(s))
        fig, axes = plt.subplots(math.ceil(len(s) / c), c, figsize=(4 * c, 3.5 * math.ceil(len(s) / c)), squeeze=False)
        for ax, (_, row) in zip(axes.flat, s.iterrows()):
            _draw(ax, g, row, cfg, ylim)
        for ax in axes.flat[len(s):]:
            ax.axis("off")
        _save(fig, out / f"{ds}_grid")

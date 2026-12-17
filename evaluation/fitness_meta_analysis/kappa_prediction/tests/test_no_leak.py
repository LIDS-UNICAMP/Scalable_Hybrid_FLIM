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
"""Nested CV never lets outer test rows reach alpha/S selection or the scaler; sanity on synthetic data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from evaluation.fitness_meta_analysis.kappa_prediction import matrix_regression as mr

CFG = dict(metrics=["m0", "m1", "m2", "m3"], alphas=[0.01, 1.0, 100.0], n_outer=5, n_inner=3, n_jobs=1)


def _df(signal, n=60, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 4)) * [1, 10, 0.1, 5] + [0, 3, -1, 0]
    k = 0.5 + 0.1 * X[:, 0] - 0.02 * X[:, 1] if signal else 0.5 + 0 * X[:, 0]
    d = pd.DataFrame(X, columns=CFG["metrics"])
    d["kappa"] = k + r.normal(scale=0.01 if signal else 0.1, size=n)
    d["model_id"], d["group_id"], d["dataset"] = np.arange(n), np.arange(n) // 2, "syn"
    return d


def test_no_leak(monkeypatch):
    d = _df(True)
    n, allrows = len(d), set(range(len(d)))
    outer = [set(te) for _, te in GroupKFold(5).split(d, groups=d.group_id)]
    events = []  # ("sel", rows) / ("fit", rows), in call order (n_jobs=1)
    sel, fit = mr._select, mr._fit
    monkeypatch.setattr(mr, "_select", lambda X, y, g, idx, cfg: events.append(("sel", set(idx))) or sel(X, y, g, idx, cfg))
    monkeypatch.setattr(mr, "_fit", lambda X, y, idx, S, a: events.append(("fit", set(idx))) or fit(X, y, idx, S, a))
    mr.run(d, CFG)
    sels = [r for e, r in events if e == "sel"]
    assert sels == [allrows - te for te in outer] + [allrows]  # alpha/S chosen on outer-train rows only
    cur = None
    for e, r in events:  # every scaler+Ridge fit (scaler lives in the pipeline) stays inside its outer train
        if e == "sel":
            cur = r
        else:
            assert r <= cur, "outer test rows reached a fit"


def test_recovers_linear():
    err, T = mr.run(_df(True), CFG)
    s = err[err.model == "selected"].iloc[0]
    assert s.beats_baseline and s.R2_cv > 0.9 and set(s.metrics_selected.split(",")) >= {"m0", "m1"}
    o = T[T.scale == "original"].iloc[0]
    assert abs(o.m0 - 0.1) < 0.01 and abs(o.m1 + 0.02) < 0.002 and abs(o.b - 0.5) < 0.05


def test_noise_no_gain():
    err, _ = mr.run(_df(False, seed=1), CFG)
    assert (err.R2_cv < 0.1).all() and (err.MAE > 0.95 * err.MAE_baseline).all()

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
"""Kappa prediction from label-free metrics: kappa_hat = M T + b (Ridge, nested group CV).

run(df, cfg) -> (err_df, T_df). Outer GroupKFold gives out-of-fold errors; the inner
GroupKFold (train rows only) picks alpha and the metric subset S by the 1-SE rule.
cfg keys: metrics, alphas, n_outer, n_inner, n_jobs.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _fit(X, y, idx, S, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[np.ix_(idx, S)], y[idx])


def _select(X, y, g, idx, cfg):
    """Return (S, alpha, alpha_all) using only rows idx; S by 1-SE rule, alpha_all for S = all."""
    p = X.shape[1]
    subsets = [list(c) for k in range(1, p + 1) for c in combinations(range(p), k)]
    k = min(cfg["n_inner"], len(np.unique(g[idx])))
    folds = [(idx[a], idx[b]) for a, b in GroupKFold(k).split(idx, groups=g[idx])]
    rows = []
    for S in subsets:
        for a in cfg["alphas"]:
            e = [mean_absolute_error(y[te], _fit(X, y, tr, S, a).predict(X[np.ix_(te, S)])) for tr, te in folds]
            rows.append((len(S), np.mean(e), np.std(e, ddof=1) / np.sqrt(k), S, a))
    best = min(rows, key=lambda r: r[1])
    S, a = min((r for r in rows if r[1] <= best[1] + best[2]), key=lambda r: (r[0], r[1]))[3:]
    a_all = min((r for r in rows if r[0] == p), key=lambda r: r[1])[4]
    return S, a, a_all


def _outer(X, y, g, tr, te, cfg):
    S, a, a_all = _select(X, y, g, tr, cfg)
    full = list(range(X.shape[1]))
    return te, _fit(X, y, tr, full, a_all).predict(X[np.ix_(te, full)]), \
        _fit(X, y, tr, S, a).predict(X[np.ix_(te, S)]), np.full(len(te), y[tr].mean())


def _one(d, cfg):
    names = [m for m in cfg["metrics"] if m in d and d[m].notna().any()]
    d = d.dropna(subset=names + ["kappa"]).reset_index(drop=True)
    X, y, g, n = d[names].to_numpy(float), d["kappa"].to_numpy(float), d["group_id"].to_numpy(), len(d)
    k = min(cfg["n_outer"], len(np.unique(g)))
    res = Parallel(n_jobs=cfg.get("n_jobs", 1))(
        delayed(_outer)(X, y, g, tr, te, cfg) for tr, te in GroupKFold(k).split(X, groups=g))
    pa, ps, pb = (np.empty(n) for _ in range(3))
    for te, a_, s_, b_ in res:
        pa[te], ps[te], pb[te] = a_, s_, b_
    S, a, a_all = _select(X, y, g, np.arange(n), cfg)
    full = list(range(len(names)))
    ds, err = d["dataset"].iloc[0], []
    for model, pred, SS, al in (("all", pa, full, a_all), ("selected", ps, S, a)):
        m = _fit(X, y, np.arange(n), SS, al)
        mae, mae_b = mean_absolute_error(y, pred), mean_absolute_error(y, pb)
        err.append(dict(dataset=ds, N=n, p=len(names), model=model,
                        metrics_selected=",".join(names[i] for i in SS), MAE=mae,
                        RMSE=np.sqrt(mean_squared_error(y, pred)), R2_cv=r2_score(y, pred),
                        R2_train=r2_score(y, m.predict(X[:, SS])), MAE_baseline=mae_b,
                        beats_baseline=mae < mae_b, unreliable=n < 30))
    sc, rg = m.named_steps.values()  # last m is the final selected model
    std = dict.fromkeys(names, 0.0) | {names[i]: c for i, c in zip(S, rg.coef_)}
    orig = dict.fromkeys(names, 0.0) | {names[i]: c for i, c in zip(S, rg.coef_ / sc.scale_)}
    b_orig = rg.intercept_ - np.sum(rg.coef_ * sc.mean_ / sc.scale_)
    T = [dict(dataset=ds, scale="standardized", **std, b=rg.intercept_),
         dict(dataset=ds, scale="original", **orig, b=b_orig)]
    return err, T


def run(df, cfg):
    out = [_one(d, cfg) for _, d in df.groupby("dataset")]
    return pd.DataFrame([r for e, _ in out for r in e]), pd.DataFrame([r for _, t in out for r in t])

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

"""Fitness meta-analysis tables: how well each label-free metric tracks downstream quality.

Every table is computed per (algorithm, dataset, split, label_pct) group, independent of the optimizer
that produced the candidates. Higher is better for every metric unless `direction` says "min".
"""
import json
import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split

from architecture_search.decision.pareto import hypervolume

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

METRICS = ["rankme", "twonn_id", "cluster_learnability", "selfcluster", "csao", "clid_derived", "mutual_knn", "bg_stability"]
DOWNSTREAM = ["kappa", "f1", "accuracy"]
GROUP = ["algorithm", "dataset", "split", "label_pct"]
COLUMNS = GROUP + ["cand_id", "arch_hash", "flops", "params", "latency_ms", "generation", "stage", "parent_id"] + METRICS + DOWNSTREAM
log = logging.getLogger(__name__)


def load(paths):
    """Concatenate metrics.csv files; missing optional columns become NaN."""
    df = pd.concat([pd.read_csv(p).assign(source=str(p)) for p in paths], ignore_index=True)
    return df.reindex(columns=list(dict.fromkeys(COLUMNS + list(df.columns))))


def groups(df, keys=GROUP):
    for k, g in df.groupby(keys, dropna=False, sort=True):
        yield dict(zip(keys, k)), g


def correlation(df):
    """Pearson and Spearman (with p-values) for metric x metric and metric x downstream."""
    rows = []
    for key, g in groups(df):
        for x in METRICS:
            for y in METRICS + DOWNSTREAM:
                d = g[[x, y]].dropna()
                if x == y or len(d) < 3:
                    continue
                pr, pp = stats.pearsonr(d[x], d[y])
                sr, sp = stats.spearmanr(d[x], d[y])
                rows.append({**key, "x": x, "y": y, "kind": "downstream" if y in DOWNSTREAM else "metric", "n": len(d),
                             "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
    return pd.DataFrame(rows)


def _fit(X, y):
    if sm is not None:
        r = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
        return lambda Z: np.asarray(r.predict(sm.add_constant(Z, has_constant="add")))
    return LinearRegression().fit(X, y).predict


def _r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def regression(df, test_size, folds, seed):
    """Individual and multiple OLS per downstream target: fit quality, CV, held-out test, std coefs, VIF."""
    rows, preds = [], []
    for key, g in groups(df):
        for t in DOWNSTREAM:
            for name, cols in [(m, [m]) for m in METRICS] + [("multiple", METRICS)]:
                d = g[cols + [t, "cand_id"]].dropna()
                n, p = len(d), len(cols)
                if n * test_size < 2 or n * (1 - test_size) <= p + 1 or n < folds:
                    log.warning("regression skipped %s %s %s: n=%d too small for p=%d", key, t, name, n, p)
                    continue
                X, y = d[cols].to_numpy(float), d[t].to_numpy(float)
                tr, te = train_test_split(np.arange(n), test_size=test_size, random_state=seed)
                f = _fit(X[tr], y[tr])
                ptr, pte = f(X[tr]), f(X[te])
                r2 = _r2(y[tr], ptr)
                cv = [_r2(y[b], _fit(X[a], y[a])(X[b])) for a, b in KFold(folds, shuffle=True, random_state=seed).split(X)]
                beta = np.linalg.lstsq((X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std(), rcond=None)[0]
                vif = [1 / (1 - _r2(X[:, j], _fit(np.delete(X, j, 1), X[:, j])(np.delete(X, j, 1)))) if p > 1 else 1.0
                       for j in range(p)]
                rows.append({**key, "target": t, "model": name, "n_train": len(tr), "n_test": len(te),
                             "r2_train": r2, "adj_r2_train": 1 - (1 - r2) * (len(tr) - 1) / (len(tr) - p - 1),
                             "r2_test": _r2(y[te], pte), "mae_test": np.abs(y[te] - pte).mean(),
                             "rmse_test": np.sqrt(((y[te] - pte) ** 2).mean()),
                             "cv_r2_mean": np.mean(cv), "cv_r2_std": np.std(cv),
                             **{f"std_coef_{c}": b for c, b in zip(cols, beta)}, **{f"vif_{c}": v for c, v in zip(cols, vif)}})
                for part, idx, pr in [("train", tr, ptr), ("test", te, pte)]:
                    preds.append(pd.DataFrame({**key, "target": t, "model": name, "part": part,
                                               "cand_id": d["cand_id"].to_numpy()[idx], "y_true": y[idx], "y_pred": pr}))
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def selection(df, k, direction):
    """Top-K by each column: cross-evaluation matrix, Top-K downstream stats and overlap (intersection, Jaccard)."""
    cross, top, over = [], [], []
    cols = METRICS + DOWNSTREAM
    for key, g in groups(df):
        s = g[cols] * [-1 if direction.get(c) == "min" else 1 for c in cols]
        rank = s.rank(pct=True)
        sel = {c: s[c].dropna().nlargest(k).index for c in cols}
        for i in cols:
            for j in cols:
                inter = len(sel[i].intersection(sel[j]))
                cross.append({**key, "selector": i, "scorer": j, "k": len(sel[i]), "mean_pct_rank": rank.loc[sel[i], j].mean()})
                over.append({**key, "a": i, "b": j, "intersection": inter, "jaccard": inter / max(len(sel[i].union(sel[j])), 1)})
            for t in DOWNSTREAM:
                v = g.loc[sel[i], t]
                top.append({**key, "selector": i, "target": t, "k": len(v), "mean": v.mean(), "median": v.median(),
                            "std": v.std(), "best": v.max(), "members": ";".join(g.loc[sel[i], "cand_id"].astype(str))})
    return pd.DataFrame(cross), pd.DataFrame(top), pd.DataFrame(over)


def evolution(df, state_paths):
    """Cumulative HV and population per generation, from search_state.json jobs and from metrics (1-kappa, flops)."""
    rows = []
    for path in state_paths:
        st = json.load(open(path))
        jobs = [j for j in st["jobs"] if j.get("status", "ok") == "ok" and j.get("F") is not None]
        for gen in sorted({j["generation"] for j in jobs}):
            F = np.array([j["F"] for j in jobs if j["generation"] <= gen], float)
            ref = np.broadcast_to(np.asarray(st["config"].get("ref_point", 1.1), float), F.shape[1:])
            rows.append({"source": str(path), "generation": gen, "hv": hypervolume(F, ref),
                         "population": sum(j["generation"] == gen for j in jobs)})
    for key, g in groups(df):
        g = g.dropna(subset=["generation", "kappa", "flops"])
        F = np.c_[1 - g["kappa"], g["flops"] / g["flops"].max()]
        for gen in sorted(g["generation"].unique()):
            rows.append({**key, "source": "metrics", "generation": gen, "hv": hypervolume(F[(g["generation"] <= gen).to_numpy()]),
                         "population": int((g["generation"] == gen).sum())})
    return pd.DataFrame(rows)

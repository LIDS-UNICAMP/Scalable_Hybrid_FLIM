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

"""Per-dataset model table (contract: models.csv) from a search strategy. ga: the results.csv of the GA runs
(one per fitness source); modehb/hmodehb: the metrics.csv of evaluation/clustering/post_search.py.

    python -m evaluation.fitness_meta_analysis.kappa_prediction --config experiments/evaluation/kappa_prediction/ga.yaml"""
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from architecture_search.metrics.registry import METRICS, clid_over_archive

METRIC_IDS = list(METRICS)   # rankme, twonn_id, cluster_learnability, selfcluster, csao, clid_derived, mutual_knn, bg_stability
COLS = ["model_id", "dataset", "strategy", "seed", "fitness_source", "fitness_sources", "group_id", *METRIC_IDS,
        "flops", "params", "kappa", "f1", "n_test", "status", "exclusion_reason", "cfg_json"]
CHECKED = [m for m in METRIC_IDS if m not in ("clid_derived", "bg_stability")] + ["flops", "params"]


def ga(cfg, ds):
    g, frames = cfg["ga"], []
    for src in g["sources"]:
        p = Path(g["path"].format(root=g["roots"][ds], metric=src, ds=ds))
        if not p.exists():
            tqdm.write(f"[table] missing {p}")
            continue
        d = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ("cfg_hash", "status", "cfg_json", "flops", "params")
                        or c.startswith("unsup_"))
        frames.append(d[d.status == "ok"].assign(fitness_source=src))
    d = pd.concat(frames, ignore_index=True)
    d = d.rename(columns={f"unsup_{m}": m for m in METRIC_IDS})
    src = d.groupby("cfg_hash", sort=False).fitness_source.agg(lambda s: ";".join(dict.fromkeys(s)))
    d = d.drop_duplicates("cfg_hash").set_index("cfg_hash").assign(fitness_sources=src).reset_index()
    return d.rename(columns={"cfg_hash": "model_id"}).assign(seed=cfg["seed"])


def modehb(cfg, ds):
    """Stub: post_search metrics.csv rows of this dataset, one model per (cand_id, fidelity)."""
    d = pd.read_csv(cfg["modehb"]["metrics_csv"][ds])
    return d.assign(model_id=d.cand_id.astype(str) + "/" + d.fidelity.astype(str), fitness_source=d.algorithm,
                    fitness_sources=d.algorithm, seed=d.search_seed)


def _exclude(d):
    """Never impute: non-finite metric/cost or a constant (degenerate) column value is logged and excluded."""
    v = d[CHECKED].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(v.to_numpy(float))
    d["exclusion_reason"] = ["nonfinite:" + ",".join(np.array(CHECKED)[b]) if b.any() else "" for b in bad]
    d["status"] = np.where(d.exclusion_reason == "", "ok", "excluded")
    return d


def _sample(d, n, seed, bins):
    """Deterministic stratified sample: an equal share per fitness source and per quantile bin of each metric."""
    ok = d[d.status == "ok"]
    if len(ok) <= n:
        return set(ok.model_id)
    rng = np.random.default_rng(seed)
    strata = [ok.model_id[ok.fitness_source == s] for s in sorted(ok.fitness_source.unique())]
    for m in CHECKED:
        q = pd.qcut(ok[m].rank(method="first"), bins, labels=False)
        strata += [ok.model_id[q == b] for b in range(bins)]
    share, chosen = max(1, n // len(strata)), []
    for s in strata:
        chosen += [x for x in rng.permutation(s.to_numpy()) if x not in chosen][:share]
    rest = rng.permutation([x for x in ok.model_id if x not in set(chosen)])
    return set(chosen[:n] + list(rest[: n - len(chosen)]))


def run(cfg):
    """Writes <out_root>/<ds>/models.csv for every dataset; status: sampled | ok (not sampled) | excluded."""
    out = {}
    for ds in cfg["datasets"]:
        d = _exclude({"ga": ga, "modehb": modehb, "hmodehb": modehb}[cfg["strategy"]](cfg, ds))
        ok = d.status == "ok"
        # clid_derived is a min-max over the archive: recomputed over the deduped, included table of this dataset
        d["clid_derived"] = np.nan
        d.loc[ok, "clid_derived"] = clid_over_archive(d.loc[ok, "cluster_learnability"].to_numpy(float),
                                                      d.loc[ok, "twonn_id"].to_numpy(float))
        s = cfg["sample"]
        d.loc[d.model_id.isin(_sample(d, s["n"], s["seed"], s["bins"])), "status"] = "sampled"
        d = d.assign(dataset=ds, strategy=cfg["strategy"], group_id=d.model_id).reindex(columns=COLS)
        p = Path(cfg["out_root"]) / ds / "models.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(p, index=False)
        out[ds] = d
        tqdm.write(f"[table] {ds}: {len(d)} unique, {(d.status == 'excluded').sum()} excluded "
                   f"({d.exclusion_reason[d.status == 'excluded'].value_counts().to_dict()}), "
                   f"{(d.status == 'sampled').sum()} sampled -> {p}")
    return out

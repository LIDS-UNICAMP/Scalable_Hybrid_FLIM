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

"""Label-free metric registry: thin adapter over evaluation/clustering/metrics (no formula lives here).
Every fn takes emb = {"z", optional "is_train", "z_nobg", plus "k", "seed" injected by compute}."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from evaluation.clustering.metrics.clid import clid, cluster_learnability
from evaluation.clustering.metrics.dimension_utilization import dimension_utilization
from evaluation.clustering.metrics.neighborhood.mutual_knn import knn, mutual_knn
from evaluation.clustering.metrics.neighborhood.neighborhood_stability import neighborhood_stability
from evaluation.clustering.metrics.rankme import rankme
from evaluation.clustering.metrics.selfcluster import selfcluster
from evaluation.clustering.metrics.twonn import twonn


@dataclass(frozen=True)
class Metric:
    id: str
    direction: str  # 'max' | 'min' | 'log_only'
    fn: Callable[[dict], float]
    needs: tuple[str, ...]


def _is_train(e):
    if "is_train" in e:
        return np.asarray(e["is_train"], bool)
    n = len(e["z"])
    m = np.zeros(n, bool)
    m[np.random.default_rng(e["seed"]).permutation(n)[: n // 2]] = True
    return m


_SPECS = [
    ("rankme", "max", lambda e: rankme(e["z"]), ("z",)),
    ("twonn_id", "max", lambda e: twonn(e["z"]), ("z",)),
    ("cluster_learnability", "max", lambda e: cluster_learnability(e["z"], _is_train(e), e["seed"]), ("z",)),
    ("selfcluster", "min", lambda e: selfcluster(e["z"]), ("z",)),
    ("csao", "log_only", lambda e: float(dimension_utilization(e["z"])[2].mean()), ("z",)),
    ("clid_derived", "max", lambda e: float("nan"), ("z",)),  # needs the whole archive: clid_over_archive
    ("mutual_knn", "max", lambda e: mutual_knn(knn(e["z"], e["k"])), ("z",)),
    ("bg_stability", "max", lambda e: neighborhood_stability(knn(e["z"], e["k"]), knn(e["z_nobg"], e["k"])),
     ("z", "z_nobg")),
]
METRICS: dict[str, Metric] = {s[0]: Metric(*s) for s in _SPECS}


def clid_over_archive(cl, id_):
    """CLID over all archive candidates (min-max across them), via the existing clid.clid."""
    return clid(cl, id_)


def _bad(z):
    z = np.asarray(z, float)
    if z.ndim != 2:
        return "not_2d"
    if not np.isfinite(z).all():
        return "nonfinite_z"
    if len(z) < 4:
        return "n_lt_4"
    if z.std(0).max() < 1e-12:
        return "collapsed"
    return ""


def compute(ids: list[str], emb: dict, k: int = 10, seed: int = 0) -> dict[str, dict]:
    e = {**emb, "k": k, "seed": seed}
    out = {}
    for i in ids:
        m = METRICS.get(i)
        missing = [x for x in (m.needs if m else ()) if emb.get(x) is None]
        reason = ("unknown_id" if m is None else
                  ("no_mask" if missing[0] == "z_nobg" else f"no_{missing[0]}") if missing else
                  next((r for x in m.needs if (r := _bad(emb[x]))), ""))
        v = float("nan")
        if not reason:
            try:
                v = float(m.fn(e))
                reason = "" if np.isfinite(v) else ("needs_archive" if i == "clid_derived" else "nonfinite_value")
            except Exception as ex:  # contract: never raise
                v, reason = float("nan"), f"error: {type(ex).__name__}: {ex}"
        out[i] = {"value": v, "ok": not reason, "reason": reason}
    return out

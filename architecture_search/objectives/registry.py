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
"""Label-free objective vector (``fitness:`` YAML block): unsupervised metrics + cost, all minimised.

Active only when the block has ``mode`` (the legacy ``fitness: {knn_k, ...}`` keys stay label-free
diagnostics and the search keeps kappa_flops). kappa NEVER enters this vector.

Fixed, rank-free transforms (no population statistics, a candidate's value never depends on others):
* rankme, twonn_id (>0, unbounded): t = log1p(v) / log1p(4096)   (4096 > max embed_dim 2560)
* clid_derived (clid.clid = minmax(cl) + minmax(id) over the archive, in [0, 2]): t = v / 2
* cluster_learnability, selfcluster, mutual_knn, bg_stability (in [0, 1]): t = v
t is clipped to [0, 1]; direction 'max' -> 1 - t, 'min' -> t; a failed / not-ok metric -> 1.0.
combined: one objective = sum(w * o) / sum(w). FLOPs/params: log-normalised between fixed bounds.
clid_derived is the only archive-dependent objective: ``matrix`` recomputes it over every record given."""
from __future__ import annotations

import math

import numpy as np

from architecture_search.metrics.registry import METRICS, clid_over_archive
from architecture_search.objectives.kappa_flops import FLOPS_HI, FLOPS_LO

MODES = ("single", "combined", "multi_objective")
PARAMS_LO, PARAMS_HI = 1e3, 1e8
LOG_MAX = {"rankme": 4096.0, "twonn_id": 4096.0}
CLID = "clid_derived"


class FitnessSpecError(ValueError):
    """``fitness:`` block that cannot be an objective spec (unknown id, direction mismatch, log_only...)."""


def parse(block) -> dict | None:
    """Objective spec from the YAML ``fitness:`` block, or None (legacy kappa_flops search)."""
    if not block or not block.get("mode"):
        return None
    mode = block["mode"]
    if mode not in MODES:
        raise FitnessSpecError(f"fitness.mode {mode!r} not in {MODES}")
    ids = []
    for i, m in (block.get("metrics") or {}).items():
        m = m or {}
        if i not in METRICS:
            raise FitnessSpecError(f"fitness.metrics.{i}: unknown metric (known: {sorted(METRICS)})")
        d = METRICS[i].direction
        if "direction" in m and m["direction"] != d:
            raise FitnessSpecError(f"fitness.metrics.{i}.direction {m['direction']!r} != registry {d!r}")
        if m.get("enabled", True):
            if d == "log_only":
                raise FitnessSpecError(f"fitness.metrics.{i} is log_only: it cannot be an objective")
            ids.append(i)
    if not ids or (mode == "single" and len(ids) != 1):
        raise FitnessSpecError(f"fitness.mode {mode}: {len(ids)} enabled metrics")
    w = {i: float((block.get("weights") or {}).get(i, 1.0)) for i in ids} if mode == "combined" else {}
    if any(v < 0 for v in w.values()) or (w and not sum(w.values()) > 0):
        raise FitnessSpecError(f"fitness.weights must be >= 0 with a positive sum: {w}")
    return {"mode": mode, "metrics": ids, "weights": w, "include_flops": bool(block.get("include_flops", True)),
            "include_params": bool(block.get("include_params", False)), "k": int(block.get("k", 10)),
            "test_svm": bool(block.get("test_svm", True))}


def check_masks(spec, ds_cfg) -> None:
    """bg_stability needs per-image masks: raise for a dataset without them (coconut_trees, coffee...)."""
    if spec and "bg_stability" in spec["metrics"] and not ((ds_cfg or {}).get("has_mask") and (ds_cfg or {}).get("masks_dir")):
        raise FitnessSpecError("fitness.metrics.bg_stability enabled but the dataset has no masks (has_mask/masks_dir)")


def names(spec) -> list[str]:
    m = ["combined"] if spec["mode"] == "combined" else list(spec["metrics"])
    return m + ["flops"] * spec["include_flops"] + ["params"] * spec["include_params"]


def n_obj(spec) -> int:
    return len(names(spec))


def n_metric_obj(spec) -> int:
    return 1 if spec["mode"] == "combined" else len(spec["metrics"])


def _metric_obj(i, v) -> float:
    if v is None or not math.isfinite(float(v)):
        return 1.0
    v = float(v)
    t = math.log1p(max(v, 0.0)) / math.log1p(LOG_MAX[i]) if i in LOG_MAX else v / 2 if i == CLID else v
    t = min(max(t, 0.0), 1.0)
    return 1.0 - t if METRICS[i].direction == "max" else t


def _log01(v, lo, hi) -> float:
    if v is None or not math.isfinite(float(v)):
        return 1.0
    return min(max(math.log10(max(float(v), lo) / lo) / math.log10(hi / lo), 0.0), 1.0)


def _raw(result, i):
    u = (result.get("unsup") or {}).get(i) or {}
    return u.get("value") if u.get("ok") else None


def objectives(result: dict, spec: dict, clid=None) -> list[float]:
    """Minimisation vector of one record; ``clid`` = its archive clid_derived value (None = failed)."""
    if result.get("status", "ok") != "ok":
        return [1.0] * n_obj(spec)
    o = {i: _metric_obj(i, clid if i == CLID else _raw(result, i)) for i in spec["metrics"]}
    if spec["mode"] == "combined":
        w = spec["weights"]
        out = [sum(w[i] * o[i] for i in o) / sum(w.values())]
    else:
        out = [o[i] for i in spec["metrics"]]
    if spec["include_flops"]:
        out.append(_log01(result.get("flops"), FLOPS_LO, FLOPS_HI))
    if spec["include_params"]:
        out.append(_log01(result.get("params"), PARAMS_LO, PARAMS_HI))
    return out


def matrix(results, spec) -> list[list[float]]:
    """Objective vectors of ``results``; clid_derived recomputed over all of them (the archive)."""
    clid = [None] * len(results)
    if CLID in spec["metrics"]:
        idx = [n for n, r in enumerate(results) if r.get("status", "ok") == "ok"
               and _raw(r, "cluster_learnability") is not None and _raw(r, "twonn_id") is not None]
        if idx:
            v = clid_over_archive(np.array([_raw(results[n], "cluster_learnability") for n in idx], float),
                                  np.array([_raw(results[n], "twonn_id") for n in idx], float))
            for n, x in zip(idx, v):
                clid[n] = float(x)
    return [objectives(r, spec, c) for r, c in zip(results, clid)]


def quality(F, spec) -> float:
    """Label-free scalar of a record (1 - mean metric objectives); used where MODEHB needs one number."""
    return 1.0 - float(np.mean(F[:n_metric_obj(spec)]))

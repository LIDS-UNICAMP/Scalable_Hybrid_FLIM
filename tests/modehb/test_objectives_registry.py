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
"""Label-free objective registry (objectives/registry.py) + N-objective MODEHB / GA / HMODEHB resume (CPU, mocked)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from architecture_search.metrics.registry import METRICS
from architecture_search.objectives import registry as OR
from architecture_search.strategies.modehb import modehb as M

MULTI = {"mode": "multi_objective", "include_flops": True,
         "metrics": {"rankme": {"enabled": True}, "cluster_learnability": {"enabled": True, "direction": "max"},
                     "clid_derived": {"enabled": True}, "csao": {"enabled": False}}}


def test_parse_validation():
    assert OR.parse(None) is None and OR.parse({"knn_k": 10}) is None          # legacy block: kappa_flops
    s = OR.parse(MULTI)
    assert OR.names(s) == ["rankme", "cluster_learnability", "clid_derived", "flops"] and OR.n_obj(s) == 4
    with pytest.raises(OR.FitnessSpecError, match="log_only"):
        OR.parse({"mode": "single", "metrics": {"csao": {"enabled": True}}})
    with pytest.raises(OR.FitnessSpecError, match="direction"):
        OR.parse({"mode": "single", "metrics": {"rankme": {"direction": "min"}}})
    with pytest.raises(OR.FitnessSpecError):
        OR.parse({"mode": "single", "metrics": {"rankme": {}, "twonn_id": {}}})
    with pytest.raises(OR.FitnessSpecError):
        OR.parse({"mode": "single", "metrics": {"nope": {}}})
    with pytest.raises(OR.FitnessSpecError, match="masks"):
        OR.check_masks(OR.parse({"mode": "single", "metrics": {"bg_stability": {}}}), {"has_mask": False})
    OR.check_masks(OR.parse({"mode": "single", "metrics": {"bg_stability": {}}}), {"has_mask": True, "masks_dir": "m"})


def _u(**v):
    return {i: {"value": v.get(i, float("nan")), "ok": i in v, "reason": "" if i in v else "x"} for i in METRICS}


def test_objectives_transforms_and_failures():
    s = OR.parse({"mode": "multi_objective", "metrics": {"rankme": {}, "selfcluster": {}}, "include_params": True})
    r = {"status": "ok", "unsup": _u(rankme=4096.0, selfcluster=0.25), "flops": 1e6, "params": 1e8}
    assert OR.objectives(r, s) == pytest.approx([0.0, 0.25, 0.0, 1.0])       # max -> 1-t, min -> t
    assert OR.objectives({**r, "unsup": _u()}, s)[:2] == [1.0, 1.0]           # failed metric -> worst
    assert OR.objectives({"status": "failed"}, s) == [1.0] * 4
    assert OR.objectives({**r, "quality": 1.0, "fitness_kappa": 1.0}, s) == OR.objectives(r, s)   # kappa never read
    c = OR.parse({"mode": "combined", "metrics": {"rankme": {}, "selfcluster": {}}, "weights": {"rankme": 3},
                  "include_flops": False})
    assert OR.objectives(r, c) == pytest.approx([(3 * 0.0 + 1 * 0.25) / 4])


def test_clid_recomputed_over_archive():
    s = OR.parse({"mode": "single", "metrics": {"clid_derived": {}}, "include_flops": False})
    rs = [{"status": "ok", "unsup": _u(cluster_learnability=a, twonn_id=b)} for a, b in ((0.1, 2.0), (0.9, 8.0))]
    assert OR.matrix(rs, s) == [[1.0], [0.0]]                                  # min-max over the archive
    assert OR.matrix(rs + [{"status": "ok", "unsup": _u(cluster_learnability=1.0, twonn_id=16.0)}], s)[1][0] > 0


# ─── N-objective MODEHB (fake evaluate): kappa/quality can never change the search ───
def fake_eval(quality_fn):
    def ev(genome, fidelity, ctx):
        h = int(hashlib.sha256(M.arch_hash(genome).encode()).hexdigest()[:8], 16)
        f = 1 - 1 / (1 + fidelity)
        return {"quality": quality_fn(h), "fitness_kappa": quality_fn(h), "gpu_hours": 0.01,
                "flops": sum(L["channels"] ** 2 for L in genome["layers"][:genome["depth"]]) * 9e4,
                "checkpoint": f"ckpt/{ctx['cand_id']}_{fidelity}.pt",
                "unsup": _u(rankme=float(h % 500) * f, cluster_learnability=(h % 97) / 97 * f,
                            twonn_id=1.0 + h % 13)}
    return ev


CFG = dict(seed=11, fidelities=[5, 15, 45], eta=3, max_brackets=3, stage1_brackets=1, fitness=MULTI)


def _trace(st):
    return [(j["cand_id"], j["fidelity"], j["role"], j["arch_hash"]) for j in st["jobs"]]


def test_modehb_n_objectives_kappa_blind(tmp_path):
    a = M.MODEHB(CFG, fake_eval(lambda h: (h % 1000) / 1000), tmp_path / "a").run()
    b = M.MODEHB(CFG, fake_eval(lambda h: 1 - (h % 1000) / 1000), tmp_path / "b").run()
    assert _trace(a) == _trace(b)                                              # kappa reversed: same search
    assert all(len(j["F"]) == 4 for j in a["jobs"])
    s = OR.parse(MULTI)
    assert [j["F"] for j in a["jobs"]] == OR.matrix([j["result"] for j in a["jobs"]], s)   # clid over archive
    for f in a["subpops"].values():
        assert all(m["F"] == a["jobs"][m["job"]]["F"] for m in f)
    legacy = M.MODEHB({k: v for k, v in CFG.items() if k != "fitness"}, fake_eval(lambda h: (h % 1000) / 1000),
                      tmp_path / "c").run()
    assert all(len(j["F"]) == 2 for j in legacy["jobs"])                      # no fitness block: kappa_flops


def test_modehb_resume_fitness(tmp_path):
    ev = fake_eval(lambda h: 0.5)
    full = M.MODEHB(CFG, ev, tmp_path / "full").run()
    M.MODEHB({**CFG, "max_brackets": 1}, ev, tmp_path / "rs").run()
    res = M.MODEHB(CFG, ev, tmp_path / "rs").run(resume=True)
    assert _trace(res) == _trace(full) and [j["F"] for j in res["jobs"]] == [j["F"] for j in full["jobs"]]


# ─── pymoo GA (fake pool): n_obj from the spec, RankAndCrowding, archive clid ───
def test_ga_tiny_multiobjective(tmp_path):
    rg = pytest.importorskip("architecture_search.strategies.pymoo_ga.run_ga")
    from architecture_search.strategies.pymoo_ga import space
    root = Path(rg.__file__).resolve().parents[3] / "experiments/architecture_search/search_spaces"
    ga, ds_cfg, sp = rg.load_cfgs(root, "aid", False)
    ga.update(fitness=MULTI, ga={**ga["ga"], "top_k": 3, "eliminate_duplicates": True})

    class Pool:
        def apply_async(self, fn, args):
            _, X, _ = args[0]
            cfg = space.active_config(X, sp, ds_cfg)
            h = int(space.config_hash(cfg)[:8], 16)
            row = {"status": "ok", "cfg_hash": space.config_hash(cfg), "cache_hit": False, "objective": 0.0,
                   "ch": 1.0, "dbi": 1.0 + h % 7, "silhouette": 0.1, "cfg_json": json.dumps(cfg, sort_keys=True),
                   "flops": 1e6 * (1 + h % 50), "params": 1e4,
                   "unsup_json": json.dumps(_u(rankme=float(h % 300), cluster_learnability=(h % 89) / 89,
                                               twonn_id=1.0 + h % 11))}
            return type("R", (), {"get": lambda self, timeout=None: row})()

    meta = rg.run_one(Pool(), "aid", 100, 1, ga, ds_cfg, sp, tmp_path, None, 6, 3, ga["tqdm"]["colours"])
    assert meta["n_gen"] == 3 and meta["n_evals"] >= 6
    rows = list(__import__("csv").DictReader(open(tmp_path / "results.csv")))
    assert all(len(json.loads(r["objectives"])) == 4 for r in rows)
    assert (tmp_path / "top_k.csv").exists() and (tmp_path / "best_config.yaml").exists()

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

import numpy as np

from architecture_search.metrics.registry import METRICS, clid_over_archive, compute
from evaluation.clustering.metrics.clid import clid, cluster_learnability
from evaluation.clustering.metrics.dimension_utilization import dimension_utilization
from evaluation.clustering.metrics.neighborhood.mutual_knn import knn, mutual_knn
from evaluation.clustering.metrics.neighborhood.neighborhood_stability import neighborhood_stability
from evaluation.clustering.metrics.rankme import rankme
from evaluation.clustering.metrics.selfcluster import selfcluster
from evaluation.clustering.metrics.twonn import twonn

IDS = ["rankme", "twonn_id", "cluster_learnability", "selfcluster", "csao", "clid_derived", "mutual_knn",
       "bg_stability"]
rng = np.random.default_rng(0)
Z, ZB = rng.normal(size=(40, 8)), rng.normal(size=(40, 8))
TR = np.arange(40) % 2 == 0


def test_registered_and_directions():
    assert set(METRICS) == set(IDS)
    assert {i: METRICS[i].direction for i in IDS} == dict(
        rankme="max", twonn_id="max", cluster_learnability="max", selfcluster="min", csao="log_only",
        clid_derived="max", mutual_knn="max", bg_stability="max")


def test_values_match_underlying():
    r = compute(IDS, {"z": Z, "is_train": TR, "z_nobg": ZB}, k=5, seed=3)
    want = dict(rankme=rankme(Z), twonn_id=twonn(Z), cluster_learnability=cluster_learnability(Z, TR, 3),
                selfcluster=selfcluster(Z), csao=dimension_utilization(Z)[2].mean(),
                mutual_knn=mutual_knn(knn(Z, 5)), bg_stability=neighborhood_stability(knn(Z, 5), knn(ZB, 5)))
    for i, v in want.items():
        assert r[i]["ok"] and r[i]["value"] == v, i
    assert r["clid_derived"] == {"value": r["clid_derived"]["value"], "ok": False, "reason": "needs_archive"}
    np.testing.assert_array_equal(clid_over_archive([1, 2, 3], [3, 1, 2]), clid([1, 2, 3], [3, 1, 2]))


def test_default_split_is_deterministic():
    a, b = compute(["cluster_learnability"], {"z": Z}, seed=1), compute(["cluster_learnability"], {"z": Z}, seed=1)
    assert a == b and a["cluster_learnability"]["ok"]


def test_degenerate_inputs():
    nan = Z.copy()
    nan[0, 0] = np.nan
    cases = {"nonfinite_z": nan, "n_lt_4": Z[:3], "collapsed": np.ones((40, 8))}
    for reason, z in cases.items():
        for i, v in compute(IDS, {"z": z, "z_nobg": ZB}).items():
            assert not v["ok"] and np.isnan(v["value"]) and v["reason"] == reason, (reason, i)
    assert compute(["bg_stability"], {"z": Z})["bg_stability"]["reason"] == "no_mask"
    assert compute(["nope"], {"z": Z})["nope"]["reason"] == "unknown_id"
    bad = compute(["mutual_knn"], {"z": Z[:5]}, k=10)["mutual_knn"]  # k >= n: underlying raises, compute must not
    assert not bad["ok"] and bad["reason"].startswith("error")

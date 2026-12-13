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

"""Synthetic checks with known geometry: python -m pytest evaluation/clustering/tests -q (from the repo root)."""
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize

from evaluation.clustering.analysis.cluster_distribution import cluster_distribution
from evaluation.clustering.analysis.distance_distribution import distance_distribution
from evaluation.clustering.metrics.clustering.calinski_harabasz import calinski_harabasz
from evaluation.clustering.metrics.clustering.davies_bouldin import davies_bouldin
from evaluation.clustering.metrics.clustering.dbcv import dbcv
from evaluation.clustering.metrics.neighborhood.hubness import hubness
from evaluation.clustering.metrics.neighborhood.mutual_knn import knn, mutual_knn
from evaluation.clustering.metrics.neighborhood.neighborhood_stability import neighborhood_stability
from evaluation.clustering.metrics.representation.effective_rank import effective_rank, spectrum
from evaluation.clustering.metrics.representation.spectral_entropy import spectral_entropy
from evaluation.clustering.metrics.representation.stable_rank import stable_rank
from evaluation.clustering.metrics.selfcluster import selfcluster
from evaluation.clustering.metrics.twonn import twonn

R = np.random.default_rng(0)
ISO = R.normal(size=(4000, 10))                                  # isotropic, full rank 10
LOW = R.normal(size=(4000, 2)) @ R.normal(size=(2, 10))          # rank 2 inside 10-d
SPIKE = ISO * np.r_[100, np.ones(9)]                             # one dominant direction
BLOBS, YB = make_blobs(600, 5, centers=4, cluster_std=0.3, center_box=(-20, 20), random_state=0)


def test_representation():
    assert effective_rank(spectrum(ISO))[0] > 9.5 and effective_rank(spectrum(LOW))[0] < 2.1
    assert abs(effective_rank(spectrum(ISO))[1] - 1) < 0.05
    assert stable_rank(spectrum(ISO))[0] > 8 and stable_rank(spectrum(SPIKE))[0] < 1.01
    assert spectral_entropy(spectrum(ISO)) > 0.99 and spectral_entropy(spectrum(SPIKE)) < 0.02


def test_neighborhood():
    pairs = np.repeat(np.arange(200) * 100.0, 2)[:, None] + np.tile([0, 1], 200)[:, None]   # 200 isolated pairs
    assert mutual_knn(knn(pairs, 1)) == 1
    lo, hi = hubness(knn(R.normal(size=(2000, 2)), 10)), hubness(knn(R.normal(size=(2000, 200)), 10))
    assert lo[0] < 0.5 < 1.5 < hi[0] and hi[1] > lo[1]           # hubness grows with dimension (Radovanovic 2010)
    idx = knn(ISO, 10)
    assert neighborhood_stability(idx, idx) == 1
    assert neighborhood_stability(idx, idx[R.permutation(len(idx))]) < 0.01


def test_clustering():
    bad = R.integers(0, 4, len(YB))
    assert davies_bouldin(BLOBS, YB) < 0.2 < davies_bouldin(BLOBS, bad)
    assert calinski_harabasz(BLOBS, YB) > 100 * calinski_harabasz(BLOBS, bad)
    D = pairwise_distances(BLOBS)
    assert dbcv(D, YB, 5) > 0.8 and dbcv(D, bad, 5) < 0
    noisy = YB.copy(); noisy[:300] = -1
    assert dbcv(D, noisy, 5) < dbcv(D, YB, 5)                    # noise is penalized through N
    assert davies_bouldin(BLOBS, noisy) < 0.2                    # and excluded from DB


def test_analysis():
    cd = cluster_distribution(np.r_[[-1] * 10, [0] * 60, [1] * 30])
    assert (cd["n_clusters"], cd["largest"], cd["smallest"], cd["imbalance"], cd["noise_fraction"]) == (2, 60, 30, 2, 0.1)
    dd = distance_distribution(pairwise_distances(BLOBS), YB)
    assert dd["intra_inter_ratio"] < 0.1 and dd["intra_p95"] < dd["inter_p05"]


def test_existing():
    sphere = normalize(R.normal(size=(3000, 20)))
    assert abs(selfcluster(sphere)) < 0.01 and selfcluster(np.ones((50, 20))) > 0.999
    assert abs(twonn(LOW) - 2) < 0.2 and abs(twonn(ISO) - 10) < 1.5

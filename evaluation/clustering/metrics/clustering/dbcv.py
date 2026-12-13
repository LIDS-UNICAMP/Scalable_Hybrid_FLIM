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

"""DBCV (Moulavi et al., SDM 2014), from the paper (no package in the env; follows the structure of
github.com/christopherjenness/DBCV):
- all-points core distance inside cluster C: core(x) = (sum_{o in C, o != x} (1/d(x,o))^D / (|C|-1))^(-1/D),
  D = embedding dimension (computed in log space: D is in the thousands);
- mutual reachability mr(a,b) = max(core(a), core(b), d(a,b)); MST of mr per cluster;
- DSC(C) = largest MST edge between internal nodes (degree > 1); DSPC(C,C') = min mr between internal nodes;
- V(C) = (min_C' DSPC - DSC) / max(min_C' DSPC, DSC); DBCV = sum |C|/N V(C), N includes noise (label -1),
  so noise lowers the score. Range [-1, 1], higher = dense clusters separated by sparse regions.
Limitation: with large D the core distance tends to the nearest-neighbour distance; clusters of size 1 count as 0."""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import logsumexp


def dbcv(Dm, y, dim):
    core, inner, dsc = np.zeros(len(y)), {}, {}
    for c in np.unique(y[y >= 0]):
        i = np.flatnonzero(y == c)
        if len(i) < 2:
            continue
        d = np.maximum(Dm[np.ix_(i, i)], 1e-12)
        ld = -dim * np.log(d)
        np.fill_diagonal(ld, -np.inf)
        core[i] = -(logsumexp(ld, 1) - np.log(len(i) - 1)) / dim
        mr = np.maximum(np.maximum.outer(core[i], core[i]), d)
        np.fill_diagonal(mr, 0)
        T = minimum_spanning_tree(mr).toarray()
        T = T + T.T
        inn = (T > 0).sum(1) > 1
        inn = inn if inn.any() else np.ones(len(i), bool)
        e = T[np.ix_(inn, inn)]
        dsc[c], inner[c] = (e.max() if e.max() > 0 else T.max()), i[inn]
    v = 0.0
    for c, a in inner.items():
        dspc = min(np.maximum(np.maximum.outer(core[a], core[b]), Dm[np.ix_(a, b)]).min()
                   for o, b in inner.items() if o != c)
        v += (y == c).sum() * (dspc - dsc[c]) / max(dspc, dsc[c])
    return float(v / len(y))

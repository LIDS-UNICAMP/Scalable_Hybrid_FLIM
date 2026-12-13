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

"""Metrics + t-SNE on the embeddings written by extract_embeddings.py. Same protocol for every encoder and
stage (before / after segmentation). Writes metrics.csv, metrics.md, silhouette_per_class.json, tsne_*.png."""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize

from evaluation.clustering.analysis.cluster_distribution import cluster_distribution
from evaluation.clustering.analysis.distance_distribution import distance_distribution
from evaluation.clustering.metrics.clid import clid, cluster_learnability, kmeans_labels
from evaluation.clustering.metrics.clustering.calinski_harabasz import calinski_harabasz
from evaluation.clustering.metrics.clustering.davies_bouldin import davies_bouldin
from evaluation.clustering.metrics.clustering.dbcv import dbcv
from evaluation.clustering.metrics.neighborhood.hubness import hubness
from evaluation.clustering.metrics.neighborhood.mutual_knn import knn, mutual_knn
from evaluation.clustering.metrics.neighborhood.neighborhood_stability import neighborhood_stability
from evaluation.clustering.metrics.representation.effective_rank import effective_rank, spectrum
from evaluation.clustering.metrics.representation.spectral_entropy import spectral_entropy
from evaluation.clustering.metrics.representation.stable_rank import stable_rank
from evaluation.clustering.metrics.rankme import rankme
from evaluation.clustering.metrics.dimension_utilization import dimension_utilization
from evaluation.clustering.metrics.selfcluster import selfcluster
from evaluation.clustering.metrics.silhouette import silhouette
from evaluation.clustering.metrics.twonn import twonn
from evaluation.clustering.visualization.tsne import plot, tsne

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
cfg = yaml.safe_load(open(parser.parse_args().config))
os.makedirs(cfg["out"], exist_ok=True)
classes = list(json.load(open(cfg["classes"])).values())
encs, stages = ["SPiFiL", *cfg["fms"]], ["before", "after"]

on, ks = cfg["unsupervised"]["metrics"], cfg["unsupervised"]["knn_k"]
NB = on["mutual_knn"] or on["hubness"] or on["neighborhood_stability"]
rows, per_class, maps, urows, udetail, idxs, du = [], {}, {}, [], {}, {}, {}
for e in encs:
    for st in stages:
        z = np.load(f"{cfg['emb_dir']}/{e}/{st}.npz")
        X, y, tr = z["X"].astype(np.float64), z["y"], z["is_train"]
        T = tsne(X, cfg["seed"], cfg["tsne_perplexity"])
        lab = kmeans_labels(X, cfg["seed"])            # one K-means per encoder/stage, shared by CL and below
        u, det = dict(encoder=e, stage=st), {}
        for v, Zv in (("raw", X), ("l2", normalize(X))):  # representation + neighbourhood: raw and L2-normalized
            sv = spectrum(Zv)
            if on["effective_rank"]:
                u[f"erank_{v}"], u[f"erank_norm_{v}"] = effective_rank(sv)
            if on["stable_rank"]:
                u[f"stable_rank_{v}"], u[f"stable_rank_norm_{v}"] = stable_rank(sv)
            if on["spectral_entropy"]:
                u[f"spectral_entropy_{v}"] = spectral_entropy(sv)
            if NB:
                idxs[e, st, v] = idx = knn(Zv, max(ks))     # one kNN at max k, sliced for every k
            for k in ks * NB:
                if on["mutual_knn"]:
                    u[f"mutual_knn_{v}_k{k}"] = mutual_knn(idx[:, :k])
                if on["hubness"]:
                    u[f"hub_skew_{v}_k{k}"], u[f"antihub_{v}_k{k}"] = hubness(idx[:, :k])
        Xn = normalize(X)                               # cluster metrics in the space K-means ran in
        if on["dbcv"] or on["distance_distribution"]:
            D = pairwise_distances(Xn)
        if on["dbcv"]:
            u["dbcv"] = dbcv(D, lab, X.shape[1])
        if on["davies_bouldin"]:
            u["davies_bouldin"] = davies_bouldin(Xn, lab)
        if on["calinski_harabasz"]:
            u["calinski_harabasz"] = calinski_harabasz(Xn, lab)
        if on["cluster_distribution"]:
            det["cluster_distribution"] = cd = cluster_distribution(lab)
            u |= {f"clusters_{k}": cd[k] for k in cd if k != "sizes"}
        if on["distance_distribution"]:
            det["distance_distribution"] = dd = distance_distribution(D, lab)
            u |= {f"dist_{k}": x for k, x in dd.items()}
        urows.append(u)
        udetail[f"{e}/{st}"] = det
        print(u, flush=True)
        rng = np.random.default_rng(cfg["seed"])
        for v, Zv in (("raw", X), ("centered", X - X.mean(0))):
            psed, gdu, O, P = dimension_utilization(Zv)
            boot = [dimension_utilization(Zv[rng.integers(0, len(Zv), 1000)])[:2] for _ in range(100)]
            ci = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]
            u |= {f"psed_mean_{v}": psed.mean(), f"psed_median_{v}": np.median(psed), f"psed_std_{v}": psed.std(),
                  f"psed_norm_{v}": psed.mean() / X.shape[1], f"gdu_{v}": gdu, f"gdu_norm_{v}": gdu / X.shape[1],
                  f"csao_mean_{v}": O.mean(), f"csao_median_{v}": np.median(O)}
            det[f"dim_util_{v}"] = {"psed_mean_ci95": ci([b[0].mean() for b in boot]), "gdu_ci95": ci([b[1] for b in boot]),
                                    "csao_ci95": ci([O[rng.integers(0, len(O), len(O) // 100)].mean() for _ in range(100)]),
                                    "note": "psed/gdu CI: 100 bootstrap subsamples of 1000 images (GDU depends on N)"}
            du[e, st, v] = psed, O, P
        s_full, pc_full = silhouette(X, y)
        s_tsne, pc_tsne = silhouette(T, y)
        rows.append(dict(encoder=e, stage=st, n=len(y), dim=X.shape[1], silhouette_full=s_full,
                         silhouette_tsne=s_tsne, rankme=rankme(X), twonn_id=twonn(X),
                         cluster_learnability=cluster_learnability(X, tr, cfg["seed"], lab), selfcluster=selfcluster(X), psed=u["psed_mean_raw"], gdu=u["gdu_raw"],
                         csao=u["csao_mean_raw"]))
        per_class[f"{e}/{st}"] = {"full": pc_full, "tsne": pc_tsne}
        maps[e, st] = (T, y)
        print(rows[-1], flush=True)

df = pd.DataFrame(rows)
for st in stages:                       # CLID min-max across the 3 encoders, separately per stage
    m = df.stage == st
    df.loc[m, "clid"] = clid(df.cluster_learnability[m], df.twonn_id[m])
df.to_csv(f"{cfg['out']}/metrics.csv", index=False)
# ↑ higher is better, ↓ lower is better (TwoNN ↑ as in CLID: higher ID = more expressive); best in bold
BETTER = {"silhouette_full": max, "silhouette_tsne": max, "rankme": max, "twonn_id": max,
          "cluster_learnability": max, "selfcluster": min, "clid": max,
          "psed": None, "gdu": None, "csao": None}   # None = descriptive, no best value


def table(t):
    t = t.drop(columns="stage").copy()
    kind = {"SPiFiL": "encoder + head", "DINOv2 giant": "CLS token", "AIMv2 3B": "mean token"}
    t["dim"] = [f"{d}-d ({kind.get(e, 'native')})" for e, d in zip(t.encoder, t.dim)]
    t = t.rename(columns={"dim": "embedding_dim"})
    for c, f in BETTER.items():
        best = f(t[c]) if f else None
        t[c] = [f"**{v:.4f}**" if v == best else f"{v:.4f}" for v in t[c]]
    return t.rename(columns={c: f"{c} {'↑' if f is max else '↓' if f else '-'}" for c, f in BETTER.items()}).to_markdown(index=False)


HEAD = {"before": "with background (original image)", "after": "without background (image x lesion mask)"}
NOTE = ("## Metrics\n\n"
        "- **silhouette_full ↑**: how much closer each image is to its own class than to the nearest other class, "
        "in the full embedding space (-1 to 1; ~0 = classes overlap).\n"
        "- **silhouette_tsne ↑**: the same silhouette, computed on the 2-D t-SNE map.\n"
        "- **rankme ↑**: effective number of dimensions the embedding uses (exp of the entropy of the singular values); "
        "low = collapsed into few directions.\n"
        "- **twonn_id ↑**: intrinsic dimension of the data cloud, from the ratio of the 2nd to the 1st nearest-neighbour "
        "distance; higher = more expressive (CLID convention).\n"
        "- **cluster_learnability ↑**: K-means (K = sqrt(N)) pseudo-labels, then 1-NN train -> validation accuracy on them; "
        "how easy the embedding's own clusters are to learn (no class labels).\n"
        "- **selfcluster ↓**: how clustered the L2-normalized embeddings are compared with random points on a sphere "
        "(0 = spread uniformly, 1 = all collapsed to one point).\n"
        "- **psed -**: per-sample effective dimension, exp(entropy of z_i^2 / ||z_i||^2), mean over images; "
        "how many dims one image uses.\n"
        "- **gdu -**: global dimension utilization, exp(entropy of the mean energy profile); how many dims the set uses.\n"
        "- **csao -**: mean Bhattacharyya overlap of the energy profiles over all image pairs; 1 = every image uses the "
        "same dims, 0 = disjoint dims. Low psed + high csao = shared concentration; low psed + high gdu + low csao = "
        "distributed concentration. Descriptive, not 'better' (raw embedding; centered version in the label-free table).\n"
        "- **clid ↑**: min-max(cluster_learnability) + min-max(twonn_id) across the 3 encoders of the same table; "
        "only comparable within a table.\n\n"
        "↑ = higher is better, ↓ = lower is better; best value per column in bold.\n\n"
        "Both tables: no backpropagation, frozen encoders, inference only; they differ only in the input image.\n\n"
        "Pure encoders: frozen pretrained weights, native embedding, no TTA/GeM/whitening/fine-tuning.\n"
        "- DINOv2 giant: CLS token (1536-d). AIMv2 3B: mean token (3072-d).\n"
        "- SPiFiL: checkpoint encoder + its own readout head (1280-d, the same readout the SVM uses). "
        "Its weights came from the hybrid search (SPiFiL init + SSL backprop on the original images), "
        "done before this evaluation; nothing was trained here.\n\n")
open(f"{cfg['out']}/metrics.md", "w").write(
    NOTE + "\n\n".join(f"## {HEAD[st]}\n\n" + table(df[df.stage == st]) for st in stages) + "\n")
json.dump(per_class, open(f"{cfg['out']}/silhouette_per_class.json", "w"), indent=1)

# ---- unsupervised (label-free) block: separate files, existing outputs untouched
ud = pd.DataFrame(urows)
if on["neighborhood_stability"]:                # same images, same order in both stages (asserted below)
    for e in encs:
        assert (np.load(f"{cfg['emb_dir']}/{e}/before.npz")["names"] == np.load(f"{cfg['emb_dir']}/{e}/after.npz")["names"]).all()
        for v in ("raw", "l2"):
            for k in ks:
                ud.loc[ud.encoder == e, f"bg_stability_{v}_k{k}"] = neighborhood_stability(
                    idxs[e, "before", v][:, :k], idxs[e, "after", v][:, :k])
UP = ("erank", "stable_rank", "spectral_entropy", "mutual_knn", "dbcv", "calinski_harabasz", "bg_stability")
DOWN = ("hub_skew", "antihub", "davies_bouldin", "dist_intra_inter_ratio")
direction = {c: "higher" if c.startswith(UP) else "lower" if c.startswith(DOWN) else "descriptive"
             for c in ud.columns[2:]}
ud.to_csv(f"{cfg['out']}/unsupervised.csv", index=False)
json.dump({"direction": direction, "metrics": ud.to_dict("records"), "detail": udetail},
          open(f"{cfg['out']}/unsupervised.json", "w"), indent=1)
arrow = {"higher": "↑", "lower": "↓", "descriptive": "-"}
tr_ = ud.set_index(ud.encoder.str.split().str[0] + " / " + ud.stage.map({"before": "with bg", "after": "without bg"}))
tr_ = tr_.drop(columns=["encoder", "stage"]).T
tr_.insert(0, "dir", [arrow[direction[c]] for c in tr_.index])
open(f"{cfg['out']}/unsupervised.md", "w").write(
    "# Label-free metrics (K-means K = sqrt(N) on L2-normalized embeddings; see README)\n\n"
    "↑ / ↓ = usual preferable direction, not proof of a better representation; - = descriptive.\n\n"
    + tr_.to_markdown(floatfmt=".4g") + "\n")
open(f"{cfg['out']}/metrics.md", "a").write("\n" + open(f"{cfg['out']}/unsupervised.md").read().replace("# Label", "## Label"))

for (e, st), (T, y) in maps.items():            # one figure per encoder, one folder per background setting
    r = df[(df.encoder == e) & (df.stage == st)].iloc[0]
    d = f"{cfg['out']}/tsne/{HEAD[st].split(' (')[0].replace(' ', '_')}"
    os.makedirs(d, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    plot(ax, T, y, classes, f"{e} | {HEAD[st].split(' (')[0]}\n"
                            f"silhouette: full {r.silhouette_full:.3f}, t-SNE {r.silhouette_tsne:.3f}")
    ax.legend(markerscale=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{d}/{e.split()[0]}.png", dpi=150)
    plt.close(fig)
for v in ("raw", "centered"):                  # PSED distribution, overlap histogram, energy heatmap
    d = f"{cfg['out']}/dim_util/{v}"
    os.makedirs(d, exist_ok=True)
    for st in stages:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for e in encs:
            psed, O, P = du[e, st, v]
            D = P.shape[1]
            ax[0].hist(psed / D, 60, histtype="step", density=True, label=f"{e} (D={D})")
            ax[1].hist(O, 60, histtype="step", density=True, label=e)
        ax[0].set(xlabel="PSED / D", title=f"PSED | {HEAD[st].split(' (')[0]} | {v}")
        ax[1].set(xlabel="pairwise overlap (Bhattacharyya)", title="CSAO distribution")
        ax[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(f"{d}/psed_csao_{st}.png", dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(1, len(encs), figsize=(5 * len(encs), 4))
        for a, e in zip(ax, encs):              # 200 images x dims sorted by mean energy
            P = du[e, st, v][2]
            o = np.argsort(-P.mean(0))
            a.imshow(np.log10(P[:200][:, o] + 1e-8), aspect="auto", cmap="magma", vmin=-6)
            a.set(title=e, xlabel="dimension (sorted by mean energy)", ylabel="image")
        fig.tight_layout()
        fig.savefig(f"{d}/energy_heatmap_{st}.png", dpi=150)
        plt.close(fig)
print(open(f"{cfg['out']}/metrics.md").read())

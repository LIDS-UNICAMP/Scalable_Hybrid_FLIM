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
"""PCA 2D dos embeddings de remote_sensing (treino+validacao, sem teste): SPiFiL+Hybrid c00004 f200,
DINOv2 e AIMv2. Silhueta do k-means (k = n. de classes) no embedding cheio e no PCA 2D."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from architecture_search.strategies.modehb.svm_on_demand import _features
from architecture_search.strategies.progressive_nas.progressive_data import load_data

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
cfg = yaml.safe_load(open(ap.parse_args().config))
os.makedirs(cfg["out"], exist_ok=True)
classes = list(json.load(open(cfg["classes"])).values())

d = yaml.safe_load(open(cfg["run_config"]))["data"]
d.update(num_workers=8, shuffle_train=False)
tr, va, _, _ = load_data({k: v for k, v in d.items() if k not in ("ram_cache", "val_max_samples", "drop_last")},
                         os.path.join(cfg["out"], "data"))
loaders = [torch.utils.data.DataLoader(l.dataset, batch_size=32, num_workers=8) for l in (tr, va)]
names = [os.path.splitext(s.name)[0] for l in loaders for s in l.dataset.samples]
import sys, architecture_search.strategies as _s, architecture_search.strategies.modehb as _m
sys.modules["ga_search"], sys.modules["ga_search.modehb"] = _s, _m   # pickle antigo
ck = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
X, y = zip(*[_features(ck["encoder"], ck["head"], l, torch.device("cpu")) for l in loaders])
embs = {"SPiFiL + Hybrid (c00004 f200)": (np.concatenate(X), np.concatenate(y) - 1)}   # rotulos 1..14 -> 0..13 (FMs)
for title, fm in cfg["fms"].items():
    z = np.load(os.path.join(cfg["fm_emb"], fm, "remote_sensing.npz"), allow_pickle=True)
    idx = {os.path.splitext(str(n))[0]: i for i, n in enumerate(z["names"])}
    sel = [idx[n] for n in names]
    embs[title] = (z["X"][sel], z["y"][sel])

# repeticoes: semente do k-means e do t-SNE varia; PCA, LDA e embeddings sao deterministicos
rep = []
for title, (X, y) in embs.items():
    k, ntr = len(classes), len(loaders[0].dataset)
    Z = PCA(2).fit_transform(X)
    W = LDA(n_components=2, solver="eigen", shrinkage="auto").fit(X[:ntr], y[:ntr]).transform(X)[ntr:]
    r = {s: [] for s in ("full", "pca2", "lda2_val", "tsne2")}
    for sd in cfg["seeds"]:
        km = lambda A: silhouette_score(A, KMeans(k, n_init=10, random_state=sd).fit_predict(A))
        T = TSNE(2, perplexity=30, init="pca", random_state=sd).fit_transform(X)
        for key, A in (("full", X), ("pca2", Z), ("lda2_val", W), ("tsne2", T)):
            r[key].append(float(km(A)))
    rep.append(dict(model=title, seeds=cfg["seeds"], runs=r,
                    mean={a: float(np.mean(v)) for a, v in r.items()}, std={a: float(np.std(v, ddof=1)) for a, v in r.items()}))
    print(title, {a: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" for a, v in r.items()}, flush=True)
json.dump(rep, open(os.path.join(cfg["out"], "silhouette_5seeds.json"), "w"), indent=1)
ms = {r['model']: {a: f"{r['mean'][a]:.3f} ± {r['std'][a]:.3f}" for a in r['mean']} for r in rep}
n_s = len(cfg['seeds'])

colors = plt.cm.tab20(np.linspace(0, 1, 20))[: len(classes)]
rows = []
for title, (X, y) in embs.items():
    k = len(classes)
    only_tsne = title in cfg.get("tsne_only", [])
    P = PCA(2, random_state=cfg["seed"]).fit(X)
    Z = P.transform(X)
    s_full = silhouette_score(X, KMeans(k, n_init=10, random_state=cfg["seed"]).fit_predict(X))
    s_2d = silhouette_score(Z, KMeans(k, n_init=10, random_state=cfg["seed"]).fit_predict(Z))
    rows.append(dict(model=title, dim=X.shape[1], n=len(y), pca_var=float(P.explained_variance_ratio_.sum()),
                     silhouette_kmeans_full=float(s_full), silhouette_kmeans_pca2=float(s_2d)))
    ntr = len(loaders[0].dataset)
    L = LDA(n_components=2, solver="eigen", shrinkage="auto").fit(X[:ntr], y[:ntr])           # LDA ajustada so no treino
    W = L.transform(X)
    s_lda = silhouette_score(W[ntr:], KMeans(k, n_init=10, random_state=cfg["seed"]).fit_predict(W[ntr:]))
    rows[-1].update(silhouette_kmeans_lda2_val=float(s_lda))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c in range(k):
        m = y == c
        ax.scatter(W[:ntr][m[:ntr], 0], W[:ntr][m[:ntr], 1], s=6, color=colors[c], alpha=.15, edgecolors="none")
        ax.scatter(W[ntr:][m[ntr:], 0], W[ntr:][m[ntr:], 1], s=22, color=colors[c], label=classes[c],
                   edgecolors="k", linewidths=.3)
    ax.set(xlabel="LD1", ylabel="LD2",
           title=f"{title}  |  LDA shrinkage (ajuste no treino)  |  dim {X.shape[1]}\n"
                 f"silhueta k-means (k={k}) na validacao LDA 2D: {ms[title]['lda2_val']} ({n_s} sementes)  (claro = treino, borda = validacao)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False, markerscale=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    only_tsne or fig.savefig(os.path.join(cfg["out"], "LDA_" + title.split(" (")[0].replace(" ", "_").replace("+", "") + ".png"), dpi=150)
    plt.close(fig)
    T = TSNE(2, perplexity=30, init="pca", random_state=cfg["seed"]).fit_transform(X)
    s_ts = silhouette_score(T, KMeans(k, n_init=10, random_state=cfg["seed"]).fit_predict(T))
    rows[-1].update(silhouette_kmeans_tsne2=float(s_ts))
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c in range(k):
        m = y == c
        ax.scatter(T[m, 0], T[m, 1], s=12, color=colors[c], label=classes[c], alpha=.85, edgecolors="none")
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title=f"{title}  |  t-SNE (perplexity 30)  |  dim {X.shape[1]}\n"
           f"silhueta k-means (k={k}) no t-SNE 2D: {ms[title]['tsne2']} ({n_s} sementes)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False, markerscale=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg["out"], "tSNE_" + title.split(" (")[0].replace(" ", "_").replace("+", "") + ".png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c in range(k):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=12, color=colors[c], label=classes[c], alpha=.8, edgecolors="none")
    ev = P.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({ev[0]:.1f}%)", ylabel=f"PC2 ({ev[1]:.1f}%)",
           title=f"{title}  |  remote_sensing  |  dim {X.shape[1]}\n"
                 f"silhueta k-means (k={k}): {ms[title]['full']} cheio, {ms[title]['pca2']} PCA 2D ({n_s} sementes)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False, markerscale=1.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    only_tsne or fig.savefig(os.path.join(cfg["out"], title.split(" (")[0].replace(" ", "_").replace("+", "") + ".png"), dpi=150)
    plt.close(fig)
json.dump(rows, open(os.path.join(cfg["out"], "silhouette.json"), "w"), indent=1)
print(json.dumps(rows, indent=1))


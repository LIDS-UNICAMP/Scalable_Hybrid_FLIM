# Embedding geometry and clustering: HAM10000

Compares SPiFiL (modehb hybrid C01, `c00001/f100`, 1280-d readout), DINOv2 giant (1536-d CLS) and AIMv2 3B (3072-d mean token) on HAM10000, with background (original image) and without background (image x lesion mask).

```bash
python -m evaluation.clustering.extract_embeddings --config evaluation/clustering/config.yaml
python -m evaluation.clustering.run_evaluation --config evaluation/clustering/config.yaml
```

`LD_LIBRARY_PATH` must point to the `scalable_FLIM` env `lib/` (PIL needs `GLIBCXX_3.4.29`).

## Protocol

- Samples: `split1_modehb` train + validation (5007 images). The test split is never read.
- With background = original image. Without background = image x ISIC 2018 lesion mask (`datasets/ham10000/masks`, background = 0), saved as JPEG q100 4:4:4.
- SPiFiL: checkpoint encoder + head, `progressive_data.load_data` transform, `svm_on_demand._features` (the same readout as the SVM).
- FMs: pure protocol, using `discovery_code/benchmark/<fm>.load()` and its timm eval transform. "With background" reuses the benchmark cache. A 64-image re-extraction must match it (cosine > 0.999).
- Every metric is computed on the same embeddings for every encoder and stage.

## Metrics and sources

| Metric | Definition used | Source |
|---|---|---|
| Silhouette | `sklearn.metrics.silhouette_samples`, ground-truth classes, Euclidean, all points; full space and t-SNE 2D; mean + per class | Rousseeuw 1987, doi:10.1016/0377-0427(87)90125-7 |
| RankMe | exp(-sum p log p), p = sigma/‖sigma‖₁ + 1e-7, raw matrix | Garrido et al., ICML 2023 (PMLR 202), eqs. 1-2 |
| TwoNN | mu = r2/r1, fit through the origin of -log(1-F) on log mu, no tail discard | Facco et al. 2017; code github.com/fmottes/TWO-NN |
| CL / CLID | K-means K = sqrt(N) on L2-normalized features, 1-NN cosine train -> val against pseudo-labels; CLID = minmax(CL) + minmax(ID) over the 3 encoders, per stage | Lu et al., arXiv:2206.01251 (TMLR 2023) |
| SelfCluster | (d‖WWᵀ‖²_F - n(d+n-1)) / ((d-1)(n-1)n), W L2-normalized | Tsitsulin et al., PMLR 221 (2023), Def. 3.5 |

t-SNE: sklearn, 2D, perplexity 30, PCA init, seed 42, the same for all.

## Deviations and limitations

- RankMe: the repo linked in the task (sirbastiano/RankMe) returns entropy / log D. We follow the paper (exp of the entropy).
- CLID and SelfCluster: no official code. They are implemented from the papers. The CLID min-max formula and split ratio are not given in the paper; we use plain min-max and the existing train/val split.
- SelfCluster: the paper text writes ‖WWᵀ‖_F. The squared norm follows from its own E[Q] = n + n(n-1)/d and max Q = n².
- TwoNN: points with an exact duplicate (r1 = 0) are dropped, as in the reference code (`dist > 0`).
- CLID depends on which models enter the min-max, so it only compares the 3 encoders within one stage.
- The masked JPEG goes through one extra compression step. The original images do not.
- The existing `evaluation/tsne.py` is tied to the parasite checkpoints, so only its settings were reused.

## Label-free metrics

None of these use labels. Each one is switched on or off in `config.yaml` under `unsupervised.metrics`, and `unsupervised.knn_k` sets the k values (default 5, 10, 20, 50). They write `unsupervised.csv` (one row per encoder and condition), `unsupervised.json` (the same rows, the direction of every column, cluster sizes and distance statistics) and `unsupervised.md` (a transposed table). The existing outputs are unchanged. Tests on synthetic data: `python -m pytest evaluation/clustering/tests -q`.

**Shared preprocessing.** All encoders use the same 5007 images in the same order, the same seed and the same settings.
- `raw` = the embedding as extracted. `l2` = each row L2-normalized.
- Spectral metrics center the columns (covariance spectrum). RankMe keeps the paper's uncentered matrix.
- Clusters come from one K-means per encoder and condition (K = round(sqrt N) = 71, L2-normalized, `n_init` 10). It is the same assignment CL/CLID uses, and it is computed once and reused. No other clustering algorithm is run.
- Cluster metrics use Euclidean distance on L2-normalized vectors, the space K-means ran in (it ranks like cosine).
- One kNN graph is built per space at the largest k and sliced for the smaller ones. One distance matrix is shared by DBCV and the distance distribution.

| Group | Metric | Definition | Direction | Measures / limitation |
|---|---|---|---|---|
| Dimensionality | `erank` | exp(H(p)), p = σ/Σσ, centered (Roy & Vetterli 2007); `_norm` = / min(N, D) | ↑ | How many directions carry variance. `_norm` compares encoders of different width. Isotropic noise also scores high. |
| Dimensionality | `stable_rank` | Σσ² / σ₁² (Rudelson & Vershynin 2007); `_norm` = / min(N, D) | ↑ | Concentration on the top direction. Ignores the shape of the tail. |
| Dimensionality | `spectral_entropy` | -Σ p log p / log min(N, D), p = σ²/Σσ² | ↑ | Spread of PCA variance, in [0, 1]. Weights the top directions more than erank does. |
| Neighbourhood | `mutual_knn` | fraction of kNN edges i→j that are reciprocal | ↑ | Symmetry of the neighbourhoods. Depends on k. |
| Neighbourhood | `hub_skew`, `antihub` | skewness of N_k; fraction with N_k = 0 (Radovanović et al. 2010) | ↓ | A few points dominate the kNN lists. Grows with intrinsic dimension. |
| Neighbourhood | `bg_stability` | mean \|kNN_with(i) ∩ kNN_without(i)\| / k | ↑ | The same image keeps its neighbours when the background is removed. This is a strong change, not a mild augmentation: no augmented embeddings are extracted, so stability under augmentation is not measured. |
| Clusters | `dbcv` | Moulavi et al. 2014, all-points core distance with D = embedding dim, MST per cluster; noise (-1) lowers it through N | ↑ | Density separation, in [-1, 1]. With large D the core distance approaches the 1-NN distance. |
| Clusters | `davies_bouldin` | mean worst (s_i+s_j)/d(c_i,c_j), sklearn; noise excluded | ↓ | Compactness against separation. Assumes convex clusters, so it favours K-means. |
| Clusters | `calinski_harabasz` | [tr B/(K-1)] / [tr W/(N-K)], sklearn; noise excluded | ↑ | Between- over within-cluster dispersion. Unbounded, so compare only at the same K and preprocessing. |
| Analysis | `clusters_*` | number of clusters, largest, smallest, imbalance, size CV, size entropy, noise fraction | descriptive | Imbalance and degenerate clusters. K-means has no noise, so the noise fraction is 0. |
| Analysis | `dist_*` | intra- and inter-cluster pair distances: mean, std, p05/p50/p95; `intra_inter_ratio` | ratio ↓ | How tight the clusters are compared with the gaps between them. |

**How to read the results.** The arrows give the usual preferable direction, not proof of a better representation. A collapsed embedding can score high on CL, DB or CH because it forms a few trivially separable clumps. Read the metrics in this order:
1. Dimensionality: erank, stable rank, entropy.
2. Neighbourhood quality: mutual kNN, hubness.
3. Compactness and separation: DB, CH, DBCV, distance ratio.
4. Density and imbalance: cluster distribution.

Silhouette (full space and t-SNE) is the only existing metric that uses labels, and it is kept unchanged. The t-SNE silhouette is a visualization aid, not a primary quality metric.

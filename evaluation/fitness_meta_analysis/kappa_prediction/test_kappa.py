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

"""TEST kappa of every sampled model of models.csv: rebuild the GA network from cfg_json, SPiFiL init exactly as the
GA (architecture_search/strategies/pymoo_ga/evaluate.py), features on train and TEST, original SVM
(core.svm.fit_svm defaults) + core.metrics.compute_metrics. bg_stability (masked datasets) on the GA eval set
(validation minus the filter images), same registry fn as MO-DEHB. Append-only, resumable, sharded by shard {index, count}.

    python -m evaluation.fitness_meta_analysis.kappa_prediction --config experiments/evaluation/kappa_prediction/preview.yaml"""
import contextlib
import csv
import io
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from spifil import SpifilEncoder
from tqdm import tqdm

from architecture_search.metrics import registry as MR
from architecture_search.strategies.pymoo_ga import data, spifil_ext, spifil_residual
from architecture_search.strategies.pymoo_ga.run_ga import _seed
from architectures.spifil.spifil import Cropped
from core.metrics import compute_metrics
from core.svm import fit_svm

HEADS = {"flatten": lambda t: t.reshape(len(t), -1), "global_avg": lambda t: t.mean((2, 3)),
         "global_max": lambda t: t.amax((2, 3))}
OUT = ["model_id", "dataset", "kappa", "f1", "acc", "n_test", "feat_dim", "bg_stability", "time_s", "status", "error"]


def _encode(learn, samples, cfg, batch, nobg=False):
    """spifil_ext.encode with the head applied per batch; nobg zeroes the background with the mask (as MO-DEHB)."""
    enc = SpifilEncoder(learn.color, learn.model).eval()
    ds, dev, out = Cropped(samples, cfg["r"], use_mask=nobg), next(learn.model.parameters()).device, []

    def lab(j):
        if nobg:
            return enc.transform([ds.load_image(j) * (ds.load_mask(j) > 0)[..., None].astype(np.uint8)])[0].cpu()
        k = (cfg["r"], samples[j].name)
        if k not in spifil_ext._LAB:
            spifil_ext._LAB[k] = enc.transform([ds.load_image(j)])[0].cpu()
        return spifil_ext._LAB[k]
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            x = torch.stack([lab(j) for j in range(i, min(i + batch, len(samples)))]).to(dev)
            out.append(HEADS[cfg["head"]](enc(x)).float().cpu())
    return torch.cat(out).numpy()


def _fit_predict(Xtr, ytr, Xte):
    return fit_svm(Xtr, ytr).predict(Xte)


def evaluate(row, ds_cfg, ga_cfg, k, bar, svm_timeout=None):
    cfg, ds, t0 = json.loads(row.cfg_json), row.dataset, time.time()
    pct, split, g = 100, 1, ga_cfg["spifil"]
    seed = _seed(ga_cfg, ds, pct, split)
    train = data.train_samples(ds_cfg, pct, split, one_per_class=cfg["one_per_class"], n_images=cfg["n_images"],
                               paper_classes=cfg["paper_classes"], seed=seed)
    svm_train, test = data._samples(ds_cfg, pct, split, ds_cfg["train_key"]), data._samples(ds_cfg, pct, split, "test")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    build = spifil_residual.build_residual_learner if cfg.get("residual") else spifil_ext.build_learner
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", message="No mask found")
        learn = build(cfg, train, device=dev, leaky_slope=g["leaky_slope"])
        learn.fit()
        bar.update()
        Xtr = _encode(learn, svm_train, cfg, g["encode_batch"])
        bar.update()
        Xte = _encode(learn, test, cfg, g["encode_batch"])
        bar.update()
        bg = float("nan")
        if ds_cfg["has_mask"]:
            used = {x.name for x in train}
            ev = [x for x in data.eval_samples(ds_cfg, pct, split) if x.name not in used]
            emb = {"z": _encode(learn, ev, cfg, g["encode_batch"]), "z_nobg": _encode(learn, ev, cfg, g["encode_batch"], True)}
            bg = MR.compute(["bg_stability"], emb, k=k, seed=seed)["bg_stability"]["value"]
        bar.update()
    del learn
    classes = sorted({s.label for s in svm_train})
    y = lambda ss: np.array([classes.index(s.label) for s in ss])
    with mp.get_context("fork").Pool(1) as pool:   # original SVM untouched; a fit past svm_timeout_s is recorded, not waited on
        pred = pool.apply_async(_fit_predict, (Xtr, y(svm_train), Xte)).get(svm_timeout)
    m = compute_metrics(y(test), pred, num_classes=len(classes))
    bar.update()
    return {"kappa": m["kappa"], "f1": m["f1"], "acc": m["acc"], "n_test": len(test), "feat_dim": Xtr.shape[1],
            "bg_stability": bg, "time_s": time.time() - t0, "status": "ok", "error": ""}


def run(cfg):
    root, sh = Path(cfg["out_root"]), cfg["shard"]
    ga_cfg = {**yaml.safe_load(Path(cfg["ga_yaml"]).read_text()), "seeds": {"base": cfg["seed"]}}  # GA run seed base
    todo = []
    for ds in cfg["datasets"]:
        d = pd.read_csv(root / ds / "models.csv")
        done = set()
        for p in (root / ds).glob("kappa_shard*.csv"):     # every shard: resume never repeats a model
            done |= set(pd.read_csv(p).model_id.astype(str))
        d = d[d.status == "sampled"].sort_values("model_id").head(cfg.get("limit"))
        todo += [r for r in d.itertuples() if r.model_id not in done]
    todo = todo[sh["index"]::sh["count"]]
    rank0, ds_cfgs = sh["index"] == 0, {ds: data.load_dataset_cfg(ds, cfg["dataset_config_dir"]) for ds in cfg["datasets"]}
    kw = dict(dynamic_ncols=True, mininterval=cfg.get("mininterval", 5), file=sys.stderr)
    top = tqdm(total=len(todo), desc=f"shard {sh['index']}/{sh['count']} models", position=0, disable=not rank0, **kw)
    for r in todo:
        bar = tqdm(total=5, desc=f"{r.dataset} {r.model_id}", position=int(rank0), leave=False, **kw)
        try:
            res = evaluate(r, ds_cfgs[r.dataset], ga_cfg, cfg.get("k", 10), bar, cfg.get("svm_timeout_s"))
        except mp.TimeoutError:
            res = {"status": "svm_timeout", "error": f"SVM fit > {cfg.get('svm_timeout_s')} s"}
        except Exception as e:   # logged, never imputed
            res = {"status": "error", "error": repr(e)[:500]}
        bar.close()
        p = root / r.dataset / f"kappa_shard{sh['index']}of{sh['count']}.csv"
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, OUT)
            if new:
                w.writeheader()
            w.writerow({"model_id": r.model_id, "dataset": r.dataset, **res})
        tqdm.write(f"[kappa] {r.dataset} {r.model_id}: kappa={res.get('kappa')} bg={res.get('bg_stability')} "
                   f"{res.get('time_s', 0):.1f}s {res['status']} {res['error'][:120]}")
        top.update()
    top.close()


def merge(cfg):
    """kappa/f1/n_test/bg_stability of the shard CSVs into models.csv; returns all datasets with kappa."""
    out = []
    for ds in cfg["datasets"]:
        p = Path(cfg["out_root"]) / ds
        d = pd.read_csv(p / "models.csv")
        sh = [pd.read_csv(q) for q in sorted(p.glob("kappa_shard*.csv"))]
        if sh:
            k = pd.concat(sh).query("status == 'ok'").drop_duplicates("model_id").set_index("model_id")
            for c in ("kappa", "f1", "n_test", "bg_stability"):
                d[c] = d.model_id.map(k[c]).fillna(d[c]) if c in k else d[c]
            d.to_csv(p / "models.csv", index=False)
        out.append(d)
    df = pd.concat(out, ignore_index=True)
    return df[df.kappa.notna()]

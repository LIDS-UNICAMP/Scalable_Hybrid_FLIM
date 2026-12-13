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

"""Post-search evaluation, independent of the optimizer: for every candidate of every search dir, the label-free
metrics of architecture_search/metrics/registry.py on the saved val_embedding.pt (never re-extracted), CLID over
the whole archive (clid_derived) and the downstream numbers already in result.json. Writes metrics.csv,
embeddings_metadata.json and selected_architectures/<metric>/topk.csv (checkpoint paths, no weights), then logs to W&B.

    python -m evaluation.clustering.post_search --config <yaml>"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from architecture_search.metrics.registry import METRICS, clid_over_archive, compute


def free(path):        # never overwrite: an existing file gets a timestamped sibling
    path = Path(path)
    return path.with_name(f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}{path.suffix}") if path.exists() else path


def rows_of(search):
    root = Path(search["dir"])
    state = json.loads((root / "search_state.json").read_text())
    hashes = {j["cand_id"]: j.get("arch_hash") for j in state.get("jobs", [])}
    seed = re.search(r"seed(\d+)", root.name)
    for rj in sorted(root.glob("candidates/*/f*/result.json")):
        r, d = json.loads(rj.read_text()), rj.parent
        emb = d / "val_embedding.pt"
        yield {"algorithm": search["algorithm"], "search_dir": str(root), "search_seed": int(seed[1]) if seed else None,
               "cand_id": d.parent.name, "fidelity": d.name, "arch_hash": hashes.get(d.parent.name),
               "checkpoint": str(d / "encoder.pt"), "embedding_path": str(emb) if emb.exists() else None,
               "flops": r.get("flops"), "params": r.get("params"),
               "val_kappa": r.get("fitness_kappa"), "val_macro_f1": r.get("fitness_macro_f1", r.get("macro_f1")),
               "val_balanced_acc": r.get("fitness_balanced_acc", r.get("balanced_acc")),
               "test_kappa": r.get("test_kappa"), "test_macro_f1": r.get("test_f1", r.get("test_macro_f1"))}


def main(cfg):
    out = Path("architecture_search/results", cfg["experiment_name"], cfg["dataset"], str(cfg["split"]),
               str(cfg["label_pct"]))
    ev = out / "clustering_evaluation"
    ev.mkdir(parents=True, exist_ok=True)
    rows = [r for s in cfg["searches"] for r in rows_of(s)]
    ids = list(METRICS)
    for r in tqdm(rows, desc="candidates"):
        r["status"] = "ok" if r["embedding_path"] else "no_val_embedding"
        if r["embedding_path"] is None:
            continue
        emb = {"z": torch.load(r["embedding_path"], map_location="cpu").float().numpy()}
        nobg = Path(r["embedding_path"]).with_name("val_embedding_nobg.pt")
        if nobg.exists():
            emb["z_nobg"] = torch.load(nobg, map_location="cpu").float().numpy()
        for m, v in compute(ids, emb, cfg["knn_k"], cfg["seed"]).items():
            r[m] = v["value"]
            if not v["ok"]:
                r[f"{m}_reason"] = v["reason"]
    arc = [r for r in rows if np.isfinite(r.get("cluster_learnability", np.nan)) and np.isfinite(r.get("twonn_id", np.nan))]
    for r, c in zip(arc, clid_over_archive([r["cluster_learnability"] for r in arc], [r["twonn_id"] for r in arc])):
        r["clid_derived"] = float(c)
        r.pop("clid_derived_reason", None)
    df = pd.DataFrame(rows)
    csv = free(ev / "metrics.csv")
    df.to_csv(csv, index=False)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"seed": cfg["seed"], "config": cfg, "git_commit": git, "metrics_csv": str(csv),
            "candidates": df[["algorithm", "search_seed", "cand_id", "fidelity", "checkpoint", "embedding_path",
                              "arch_hash", "flops", "params"]].to_dict("records")}
    free(ev / "embeddings_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    for m, k in cfg["top_k"].items():
        sel = df.dropna(subset=[m]).sort_values(m, ascending=METRICS[m].direction == "min").head(k)
        (out / "selected_architectures" / m).mkdir(parents=True, exist_ok=True)
        sel[["algorithm", "search_dir", "cand_id", "fidelity", "arch_hash", "checkpoint", m, "val_kappa", "flops",
             "params"]].to_csv(free(out / "selected_architectures" / m / "topk.csv"), index=False)
    try:
        import wandb
        run = wandb.init(project=cfg["wandb_project"], name=cfg["experiment_name"], job_type="post_search", config=cfg)
        run.log({"post_search/metrics": wandb.Table(dataframe=df.astype(str))})
        art = wandb.Artifact(f"post_search-{cfg['experiment_name']}-{cfg['dataset']}", type="clustering_evaluation")
        art.add_file(str(csv))
        run.log_artifact(art)
        run.finish()
    except Exception as exc:
        pend = ev / "pending_upload.json"
        q = json.loads(pend.read_text()) if pend.exists() else []
        q.append({"csv": str(csv), "project": cfg["wandb_project"], "time": time.time(), "error": repr(exc)})
        pend.write_text(json.dumps(q, indent=1))
    return csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    main(yaml.safe_load(open(parser.parse_args().config)))

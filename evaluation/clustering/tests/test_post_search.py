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

"""Tiny CPU check of post_search on a fake search dir: python -m pytest evaluation/clustering/tests/test_post_search.py -q"""
import json

import numpy as np
import pandas as pd
import torch

from evaluation.clustering import post_search


def test_post_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "artifacts/fake/aid/state/seed7"
    for n, cid in enumerate(["c00001", "c00002", "c00003"]):
        d = root / "candidates" / cid / "f5"
        d.mkdir(parents=True)
        (d / "encoder.pt").write_bytes(b"w")
        (d / "result.json").write_text(json.dumps({"flops": 10 * n, "params": n, "fitness_kappa": 0.1 * n}))
        if cid != "c00003":
            torch.save(torch.randn(60, 8) @ torch.randn(8, 8) * (n + 1), d / "val_embedding.pt")
    (root / "search_state.json").write_text(json.dumps({"jobs": [{"cand_id": "c00001", "arch_hash": "h1"}]}))
    import wandb
    monkeypatch.setattr(wandb, "init", lambda **kw: (_ for _ in ()).throw(RuntimeError("offline")))
    cfg = {"experiment_name": "t", "dataset": "aid", "split": "split1", "label_pct": 100, "seed": 0, "knn_k": 3,
           "wandb_project": "p", "top_k": {"rankme": 2, "clid_derived": 1}, "searches": [{"dir": str(root), "algorithm": "fake"}]}
    csv = post_search.main(cfg)
    df = pd.read_csv(csv)
    assert len(df) == 3 and (df.status == "no_val_embedding").sum() == 1
    assert df.loc[df.cand_id == "c00001", "arch_hash"].item() == "h1" and df.search_seed.eq(7).all()
    assert np.isnan(df.loc[df.cand_id == "c00003", "clid_derived"].item())
    out = tmp_path / "architecture_search/results/t/aid/split1/100"
    assert pd.read_csv(out / "selected_architectures/clid_derived/topk.csv").checkpoint.str.endswith("encoder.pt").all()
    assert len(json.loads((out / "clustering_evaluation/pending_upload.json").read_text())) == 1
    assert post_search.main(cfg) != csv                                   # second run: timestamped sibling
    assert len(json.loads((out / "clustering_evaluation/pending_upload.json").read_text())) == 2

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

"""CPU end-to-end test: synthetic metrics.csv (60 rows, 3 algorithms) + search_state.json through every step,
then the figures-only step from the stored CSVs.

    python -m pytest evaluation/fitness_meta_analysis/test_run.py -q
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evaluation.fitness_meta_analysis.analysis import METRICS

ROOT = Path(__file__).resolve().parents[2]
TABLES = ["correlation", "regression", "cross_evaluation", "topk_comparison", "overlap", "predictions"]


def _run(cfg, tmp):
    path = tmp / f"cfg_{len(list(tmp.glob('cfg_*')))}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "-m", "evaluation.fitness_meta_analysis.run", "--config", str(path)], cwd=ROOT, check=True)


def test_pipeline(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({"algorithm": np.repeat(["ga", "modehb", "lemonade"], 20), "dataset": "flowers", "split": "split1",
                       "label_pct": 100, "cand_id": [f"c{i:03d}" for i in range(n)], "arch_hash": [f"h{i}" for i in range(n)],
                       "flops": rng.uniform(1e7, 1e9, n), "params": rng.uniform(1e4, 5e6, n), "latency_ms": rng.uniform(1, 20, n),
                       "generation": np.tile(np.repeat(range(4), 5), 3), "stage": np.tile([f"B{i}" for i in range(5)], 12)})
    df["parent_id"] = [f"c{i - 5:03d}" if i % 20 >= 5 else "" for i in range(n)]
    for m in METRICS:
        df[m] = rng.normal(size=n)
    df["kappa"] = 0.5 + 0.1 * df.rankme + 0.05 * df.csao + rng.normal(0, 0.03, n)
    df["f1"], df["accuracy"] = df.kappa + 0.05, df.kappa + 0.1
    df.to_csv(tmp_path / "metrics.csv", index=False)
    jobs = [{"F": list(rng.uniform(0, 1, 2)), "generation": g, "status": "ok"} for g in range(4) for _ in range(6)]
    (tmp_path / "search_state.json").write_text(json.dumps({"jobs": jobs, "config": {"ref_point": 1.1}}))

    res = tmp_path / "res"
    cfg = {"metrics_csv": [str(tmp_path / "metrics.csv")], "search_state": [str(tmp_path / "search_state.json")],
           "results_dir": str(res), "analysis": {"topk": 5, "test_size": 0.25, "folds": 4},
           "wandb": {"enabled": True, "project": "fma_test", "mode": "offline"}}
    _run(cfg, tmp_path)
    for t in TABLES:
        assert len(pd.read_csv(res / f"{t}.csv")) > 0, t
    corr = pd.read_csv(res / "correlation.csv")
    rho = corr[(corr.algorithm == "ga") & (corr.x == "rankme") & (corr.y == "kappa")].spearman_rho.item()
    assert rho > 0.5, rho  # the planted signal is recovered
    figs = {p.name for p in (res / "figures").glob("*.png")}
    for prefix in ["correlation", "cross_evaluation", "overlap", "scatter_kappa", "distributions", "regression_fit_kappa",
                   "regression_bars_kappa", "topk_kappa", "pareto", "evolution", "stages", "parent_child", "algorithms", "scaling"]:
        assert any(f.startswith(prefix) for f in figs), prefix
    assert {p.stem for p in (res / "figures").glob("*.pdf")} == {f[:-4] for f in figs}
    assert (res / "wandb").exists() or (res / "pending_upload.json").exists()

    _run({"steps": ["figures"], "csv_dir": str(res)}, tmp_path)  # figures from the CSVs alone, in a fresh sibling
    again = [d for d in res.glob("figures_*") if d.is_dir()]
    assert len(again) == 1 and {p.name for p in again[0].glob("*.png")} == figs
    _run(cfg, tmp_path)  # never overwrite: a second run lands in a timestamped sibling
    assert len(list(tmp_path.glob("res_*"))) == 1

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

"""Fitness meta-analysis entry point, independent of the optimizers:

    python -m evaluation.fitness_meta_analysis.run --config evaluation/fitness_meta_analysis/config.yaml

Steps (YAML `steps`): analysis (CSVs into a fresh results dir), figures (from the CSVs alone), wandb.
With `steps: [figures]` the CSVs are read from `csv_dir` and the figures go to a fresh sibling folder.
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from evaluation.fitness_meta_analysis import analysis, figures

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("fitness_meta_analysis")


def fresh(path):
    """Never overwrite: an existing dir gets a timestamped sibling."""
    path = Path(path)
    if path.exists():
        path = path.with_name(f"{path.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    path.mkdir(parents=True)
    return path


def run_analysis(cfg, out):
    a = cfg.get("analysis", {})
    df = analysis.load(cfg["metrics_csv"])
    t = {"data": df, "correlation": analysis.correlation(df)}
    t["regression"], t["predictions"] = analysis.regression(df, a.get("test_size", 0.25), a.get("folds", 5), cfg.get("seed", 42))
    t["cross_evaluation"], t["topk_comparison"], t["overlap"] = analysis.selection(df, a.get("topk", 10), a.get("direction", {}))
    t["evolution"] = analysis.evolution(df, cfg.get("search_state", []))
    for name, table in t.items():
        table.to_csv(out / f"{name}.csv", index=False)
    log.info("analysis: %d rows, %d groups -> %s", len(df), df.groupby(analysis.GROUP, dropna=False).ngroups, out)


def upload(w, out):
    """W&B: figures as wandb.Image, CSVs as wandb.Table and one artifact; on failure write pending_upload.json."""
    figs, csvs = sorted(out.rglob("*.png")), sorted(out.glob("*.csv"))
    try:
        import wandb
        run = wandb.init(project=w["project"], entity=w.get("entity"), name=w.get("name", out.name),
                         mode=w.get("mode", "online"), dir=str(out), job_type="fitness_meta_analysis")
        run.log({f"figures/{p.relative_to(out).with_suffix('')}": wandb.Image(str(p)) for p in figs})
        run.log({f"tables/{p.stem}": wandb.Table(dataframe=figures._read(p)) for p in csvs if not figures._read(p).empty})
        art = wandb.Artifact(f"fitness_meta_analysis-{out.name}", type="results")
        for p in csvs:
            art.add_file(str(p))
        run.log_artifact(art)
        run.finish()
    except Exception as e:  # keep everything local and record what is pending
        log.warning("wandb upload failed (%r): see pending_upload.json", e)
        (out / "pending_upload.json").write_text(json.dumps(
            {"error": repr(e), "figures": [str(p) for p in figs], "csvs": [str(p) for p in csvs]}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(parser.parse_args().config))
    load_dotenv(ROOT / ".env")
    steps = cfg.get("steps", ["analysis", "figures", "wandb"])
    out = fresh(cfg["results_dir"]) if "analysis" in steps else Path(cfg["csv_dir"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")])
    for step in tqdm(steps, desc="fitness_meta_analysis"):
        if step == "analysis":
            run_analysis(cfg, out)
        elif step == "figures":
            figures.make_all(out, fresh(out / "figures"))
        elif step == "wandb" and cfg.get("wandb", {}).get("enabled"):
            upload(cfg["wandb"], out)
    log.info("done: %s", out)


if __name__ == "__main__":
    main()

"""run_coconut_fapesp.py <yaml> <split> <ours|twin>: re-treina (ours) ou so inicializa por SPiFiL (twin) a arquitetura do
c00015 no treino do split indicado (sem vazamento: dados = splits/split<N>.json). Saida: <out_root>/split<N>/{ours,twin}/encoder.pt"""
import copy, hashlib, subprocess, sys, yaml, torch
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R))
y = yaml.safe_load(Path(sys.argv[1]).read_text()); s = int(sys.argv[2]); mode = sys.argv[3]
base = R / y["base_ckpt"]; out = Path(y["out_root"]) / f"split{s}"; out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(next(p / "config_resolved.yaml" for p in base.parents if (p / "config_resolved.yaml").is_file()).read_text())
sj = Path(y["splits_dir"]) / f"split{s}.json"
cfg["data"].update(split=s, num_workers=y["num_workers"]); cfg["data"]["dataset_config"].update(split=s, splits=[s], split_sha256=hashlib.sha256(sj.read_bytes()).hexdigest())
cfg.update(output_dir=str(out / "ours"), device="cuda", wandb={"enabled": False}); cfg["eval"]["svm_fitness"]["wise_alphas"] = y["wise_alphas"]
(out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
if mode == "twin":
    (out / "base").mkdir(exist_ok=True); l = out / "base" / "encoder.pt"; l.unlink(missing_ok=True); l.symlink_to(base)
    sys.exit(subprocess.run([sys.executable, str(R / "research/tools/spifil_twin.py"), str(l), str(out / "twin"), "--device", "cuda"], cwd=R).returncode)
from architecture_search.strategies.modehb.run_search import Evaluator
g = copy.deepcopy(torch.load(base, map_location="cpu", weights_only=False)["genome"])
r = Evaluator(cfg, out / "ours")(g, y["fidelity"], {"cand_id": "ours", "generation": 0, "role": "ours", "parent_id": None, "rung": 0, "twin_of": None})
print("params", r["params"], "alpha", r.get("wise_alpha"), "ckpt", r["checkpoint"])

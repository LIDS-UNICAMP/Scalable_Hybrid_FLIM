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

"""Meta-fitness label-free metrics (architecture_search.metrics.registry.compute, k/seed of the searches) for
frozen FMs on the VALIDATION split only. Pure protocol: discovery_code/benchmark/<fm>.load() + timm eval
transform, native embedding. z_nobg (bg_stability) = same image with background pixels set to 0 by the mask."""
import argparse
import importlib
import json
import os
import sys

import yaml

cfg = yaml.safe_load(open((p := argparse.ArgumentParser(), p.add_argument("--config", required=True))[0]
                          .parse_args().config))
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"])

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_data_config

import architecture_search.metrics.registry as MR

for k in [k for k in sys.modules if k == "core" or k.startswith("core.")]:
    del sys.modules[k]
sys.path.insert(0, os.path.expanduser(cfg["fm_code"]))
torch.backends.cuda.matmul.allow_tf32 = True
rows = []
for title, mod in cfg["fms"].items():
    m = importlib.import_module(f"benchmark.{mod}")
    net, embed = m.load()
    net.eval().cuda()
    tf = create_transform(**resolve_data_config(pretrained_cfg=timm.get_pretrained_cfg(m.PREPROCESS).to_dict()),
                          is_training=False)
    for ds, d in cfg["datasets"].items():
        root = os.path.expanduser(d["root"])
        names = sorted(json.load(open(f"{root}/{d['split_json']}"))["validation"])

        def load(n, masked):
            im = Image.open(f"{root}/orig/{n}").convert("RGB")
            if not masked:
                return im
            mp = d["mask"].format(root=root, name=n, id=n.split("_", 1)[1].rsplit(".", 1)[0])
            mk = np.asarray(Image.open(os.path.expanduser(mp)).convert("L").resize(im.size, Image.NEAREST)) > 0
            return Image.fromarray(np.asarray(im) * mk[..., None])

        def run(masked):
            out = []
            with torch.inference_mode():
                for i in range(0, len(names), cfg["batch"]):
                    x = torch.stack([tf(load(n, masked)) for n in names[i:i + cfg["batch"]]])
                    out.append(embed(x.cuda()).float().cpu().numpy())
            return np.concatenate(out)

        emb = {"z": run(False), "z_nobg": run(True) if d.get("mask") else None}
        u = MR.compute(list(MR.METRICS), emb, k=cfg["k"], seed=cfg["seed"])
        rows.append({"model": title, "dataset": ds, "n": len(names), "dim": emb["z"].shape[1],
                     **{i: v["value"] for i, v in u.items()}})
        print(rows[-1], {i: v["reason"] for i, v in u.items() if v["reason"]}, flush=True)
        pd.DataFrame(rows).to_csv(cfg["out"], index=False)
    del net, embed
    torch.cuda.empty_cache()

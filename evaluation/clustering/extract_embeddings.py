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

"""Embeddings of HAM10000 (split1_modehb train + validation; the test split is never read) for SPiFiL,
DINOv2 and AIMv2, before segmentation (original image) and after (image x ISIC lesion mask, background = 0).
Nothing is re-implemented: SPiFiL = modehb checkpoint + load_data + svm_on_demand._features (same readout as
the SVM); FMs = discovery_code/benchmark/<fm>.load() + their timm eval transform (pure protocol). FM "before"
is the cached benchmark npz; a 64-image re-extraction is checked against it so "after" uses the same pipeline.
Writes <emb_dir>/<encoder>/<stage>.npz with X, y (0-based), names, is_train."""
import argparse
import importlib
import json
import os
import sys

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
cfg = yaml.safe_load(open(parser.parse_args().config))
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"])   # before torch: only the athena GPU from the YAML

import numpy as np
import torch
from PIL import Image
from timm.data import create_transform, resolve_data_config
import timm

from architecture_search.strategies.modehb.svm_on_demand import _features
from architecture_search.strategies.progressive_nas.progressive_data import load_data
import architecture_search.strategies as _s, architecture_search.strategies.modehb as _m
sys.modules["ga_search"], sys.modules["ga_search.modehb"] = _s, _m          # old pickle path

run = yaml.safe_load(open(cfg["run_config"]))["data"]
dc = run["dataset_config"]
split = json.load(open(dc["split_json"].replace("{root}", dc["root"]).replace("{split}", str(dc["split"]))))
names = sorted(split["train"]) + sorted(split["validation"])
is_train = np.arange(len(names)) < len(split["train"])
y = np.array([int(n.split("_")[0]) - 1 for n in names])                     # 000001_ -> class 0
dirs = {"before": dc["root"] + "/orig", "after": cfg["seg_dir"]}


def save(enc, stage, X, order):
    idx = {n: i for i, n in enumerate(order)}
    sel = [idx[n] for n in names]
    os.makedirs(f"{cfg['emb_dir']}/{enc}", exist_ok=True)
    np.savez(f"{cfg['emb_dir']}/{enc}/{stage}.npz", X=X[sel], y=y, names=names, is_train=is_train)
    print(f"[emb] {enc} {stage} {X[sel].shape}", flush=True)


# 1. segmented copy (JPEG q100, 4:4:4), skipped if present
os.makedirs(cfg["seg_dir"], exist_ok=True)
for n in names:
    if not os.path.exists(f"{cfg['seg_dir']}/{n}"):
        im = np.asarray(Image.open(f"{dirs['before']}/{n}").convert("RGB"))
        m = np.asarray(Image.open(f"{cfg['mask_dir']}/{n.split('_', 1)[1][:-4]}_segmentation.png").convert("L")) > 127
        Image.fromarray(im * m[..., None]).save(f"{cfg['seg_dir']}/{n}", quality=100, subsampling=0)

# 2. SPiFiL
ck = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
enc, head = ck["encoder"].cuda(), ck["head"].cuda()
for stage, d in dirs.items():
    data = {k: v for k, v in run.items() if k not in ("ram_cache", "val_max_samples", "drop_last")}
    data.update(num_workers=8, batch_size=32, shuffle_train=False, dataset_config={**dc, "images_dir": d})
    tr, va, _, _ = load_data(data, f"{cfg['emb_dir']}/spifil_data_{stage}")
    X = np.concatenate([_features(enc, head, l, torch.device("cuda"))[0] for l in (tr, va)])
    save("SPiFiL", stage, X, [s.name + ".jpg" for l in (tr, va) for s in l.dataset.samples])
del enc, head

# 3. FMs: discovery_code has its own `core` package; swap it in now that SPiFiL is done
for k in [k for k in sys.modules if k == "core" or k.startswith("core.")]:
    del sys.modules[k]
sys.path.insert(0, cfg["fm_code"])
torch.backends.cuda.matmul.allow_tf32 = True                                # as benchmark/common.extract
for title, mod in cfg["fms"].items():
    m = importlib.import_module(f"benchmark.{mod}")
    net, embed = m.load()
    net.eval().cuda()
    tf = create_transform(**resolve_data_config(pretrained_cfg=timm.get_pretrained_cfg(m.PREPROCESS).to_dict()),
                          is_training=False)

    def run_fm(d, ns):
        out = []
        with torch.inference_mode():
            for i in range(0, len(ns), 16):
                x = torch.stack([tf(Image.open(f"{d}/{n}").convert("RGB")) for n in ns[i:i + 16]])
                out.append(embed(x.cuda()).float().cpu().numpy())
        return np.concatenate(out)

    z = np.load(f"{cfg['fm_emb']}/{m.MODEL.split('/')[-1]}/ham10000.npz", allow_pickle=True)
    cached = dict(zip(map(str, z["names"]), z["X"]))
    a, b = run_fm(dirs["before"], names[:64]), np.stack([cached[n] for n in names[:64]])
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print(f"[check] {title}: cosine re-extraction vs cache min {cos.min():.5f}", flush=True)
    assert cos.min() > 0.999, "pipeline differs from the cached benchmark"
    save(title, "before", np.stack([cached[n] for n in names]), names)
    save(title, "after", run_fm(dirs["after"], names), names)
    del net, embed
    torch.cuda.empty_cache()

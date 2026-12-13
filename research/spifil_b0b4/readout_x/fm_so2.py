"""fm_so2.py <yaml> -- FM congelado: fm_emb (embedding do npz) e so2_4096_pca (mapa de patches) nos splits 1-3,
frações do treino por YAML. SVM = core.svm.fit_svm (via score() do eval_backbone_head_athena)."""
import json, os, sys, time, types, socket
from pathlib import Path
import numpy as np, yaml
os.environ["READOUT_SO2_DEVICE"] = "cuda"                      # antes do import do eval (so2 em fp64 na GPU)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_backbone_head_athena as E
E._setup_path(Path("/dados/home/moliveira/exps/growth/code"))
import torch, timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
M, ORG = cfg["model"], E.ORGANIZED / "coconut_trees"
dev = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("tf32", True))   # = extracao dos npz (benchmark/common.py)
out = Path(cfg["out"]); out.parent.mkdir(parents=True, exist_ok=True)
z = np.load(f"/exps/moliveira/benchmark/emb/{M}/coconut_trees.npz")
names, Y, X = [str(n) for n in z["names"]], z["y"], z["X"]
row = {n: i for i, n in enumerate(names)}
done = {(r["backbone_id"], r["head"]) for r in map(json.loads, out.read_text().splitlines())} if out.is_file() else set()
bid = lambda s, p: f"FM_{M}_coconut_trees_s{s}_p{p}"

# subconjuntos: treino do split s ∩ descritor p%; val/teste = os do split s
sub, ev = {}, {}
for s in cfg["splits"]:
    sj = ORG / "splits" / f"split{s}.json"; b = json.loads(sj.read_text()); tr = set(b["train"])
    ev[s] = {k: np.array([row[n] for n in sorted(b[k])]) for k in ("validation", "test")}
    for p in cfg["pcts"]:
        f = ORG / "splits_incremental" / f"split{s}" / f"data_descriptor_perc{p}.json"
        d = set(json.loads(f.read_text())["train"]); assert len(d & tr) >= .95 * len(d), (s, p)
        sub[s, p] = (np.array([row[n] for n in sorted(d & tr)]), sj, f, len(d))

def write(s, p, head, r, t0, extra):
    ix, sj, f, nd = sub[s, p]
    r = {"backbone_id": bid(s, p), "kind": "fm", "dataset": "coconut_trees", "split_name": f"coconut_trees/split{s} [{sj.name} md5={E.file_digest(sj)[:12]}; emb={M}]",
         "head": head, "dim": r["dim"], "kappa_val": r["kappa_val"], "f1_val": r["f1_val"], "kappa_test": r["kappa_test"], "f1_test": r["f1_test"],
         "acc_val": r["acc_val"], "acc_test": r["acc_test"], "n_train": len(ix), "n_val": len(ev[s]["validation"]), "n_test": len(ev[s]["test"]),
         "ckpt": f"/exps/moliveira/benchmark/emb/{M}/coconut_trees.npz", "torch": torch.__version__, "host": socket.gethostname(),
         "tempo": round(time.time() - t0, 1), "svm_protocol": r["svm_protocol"], "svm_fit_status": r["svm_fit_status"], "pct": p, "split": s,
         "n_train_descritor": nd, "descritor": str(f), "descritor_md5": E.file_digest(f), "meta": {"fm": M, **extra}}
    with out.open("a") as fh: fh.write(json.dumps(r, default=str) + "\n")
    print(f"[RESULT] s{s} p{p} {head} f1={r['f1_test']:.4f} kappa={r['kappa_test']:.4f}", flush=True)

def run_score(s, p, head, F, extra):
    if (bid(s, p), head) in done: return
    t0, ix = time.time(), sub[s, p][0]
    res = E.score({"train": {head: F[ix]}, "validation": {head: F[ev[s]["validation"]]}, "test": {head: F[ev[s]["test"]]}},
                  {"train": Y[ix], "validation": Y[ev[s]["validation"]], "test": Y[ev[s]["test"]]})
    write(s, p, head, res[head], t0, extra)

if cfg.get("fm_emb"):
    for (s, p) in sub: run_score(s, p, "fm_emb", X, {})

if cfg.get("so2"):
    todo = [k for k in sub if (bid(*k), "so2_4096_pca") not in done]
    if not todo: sys.exit(0)
    cache = {k: out.with_name(f"{out.stem}_so2_s{k[0]}_p{k[1]}.npy") for k in todo}
    if all(c.is_file() for c in cache.values()):   # features ja extraidas (passe 2 = ~75 min): so pontua
        for k in todo: run_score(*k, "so2_4096_pca", np.load(cache[k]), {"n_px": cfg["n_px"], "pca_pixel_seed": "indice global da imagem", "features_cache": str(cache[k])})
        sys.exit(0)
    sys.modules["benchmark.common"] = types.SimpleNamespace(extract=None)   # so p/ importar o load() do benchmark
    sys.path.append("/dados/home/moliveira/exps/discovery_code")
    import importlib
    if cfg["loader"] == "resnet50":   # pesos de benchmark/lista.py (lista nao importa aqui: core.constants do growth nao tem ORGANIZED)
        from huggingface_hub import hf_hub_download; from safetensors.torch import load_file
        net = timm.create_model("resnet50", pretrained=False, num_classes=0)
        net.load_state_dict({k: v for k, v in load_file(hf_hub_download("timm/resnet50.a1_in1k", "model.safetensors", revision="767268603ca0cb0bfe326fa87277f19c419566ef")).items() if not k.startswith("fc.")})
    else: net = importlib.import_module(f"benchmark.{cfg['loader']}").load()[0]
    net.eval().to(dev)
    L = cfg["loader"]
    def fmap(x):
        o = net.forward_features(x) if L in ("aimv2", "resnet50") else net.tokens(x) if L.startswith("ijepa") else net(x).last_hidden_state
        if L == "dinov2": o = o[:, 1:]
        if o.dim() == 4: return o
        g = int(o.shape[1] ** .5); return o[:, o.shape[1] - g * g:].reshape(o.shape[0], g, g, -1).permute(0, 3, 1, 2)
    pre = resolve_data_config(pretrained_cfg=timm.get_pretrained_cfg(str(z["preprocess"])).to_dict())
    tf = create_transform(**pre, is_training=False)
    class DS(torch.utils.data.Dataset):
        def __init__(s_, ids): s_.ids = ids
        def __len__(s_): return len(s_.ids)
        def __getitem__(s_, i): return tf(Image.open(ORG / "orig" / names[s_.ids[i]]).convert("RGB")), int(s_.ids[i])
    def loop(ids):
        yield from torch.utils.data.DataLoader(DS(ids), batch_size=cfg["batch"], num_workers=cfg.get("workers", 6))
    t0 = time.time()
    need = np.unique(np.concatenate([sub[k][0] for k in todo]))
    C = P = None
    with torch.inference_mode():
        for x, gid in loop(need):                                   # passe 1: n_px pixels por imagem de treino (semente = indice global)
            f = fmap(x.to(dev)); b, c, h, w = f.shape
            if C is None: C = c; P = torch.zeros(len(names), min(cfg["n_px"], h * w), c)
            f = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
            for j, g in enumerate(gid.tolist()):
                idx = torch.randperm(h * w, generator=torch.Generator().manual_seed(E.PCA_SEED * 1_000_003 + g))[:P.shape[1]]
                P[g] = f[j, idx.to(dev)].float().cpu()
        print(f"[pass1] {time.time()-t0:.0f}s C={C}", flush=True)
        pca = {}
        for k in todo:                                             # PCA so do treino de (s,p): momentos fp64 na GPU
            mo, s1, s2 = E.PixelMoments(cfg["n_px"]), 0, 0
            for ch in np.array_split(sub[k][0], max(1, len(sub[k][0]) // 2000)):
                Q = P[ch].reshape(-1, C).to(dev).double(); s1 = s1 + Q.sum(0).cpu(); s2 = s2 + (Q.T @ Q).cpu()
            mo.s1, mo.s2, mo.n = s1, s2, len(sub[k][0]) * P.shape[1]
            pca[k] = mo.pca(E.SO2_K[4096])
        del P
        F = {k: torch.zeros(len(names), 4096) for k in todo}
        allid = np.unique(np.concatenate([np.concatenate([sub[k][0], ev[k[0]]["validation"], ev[k[0]]["test"]]) for k in todo]))
        for x, gid in loop(allid):                                  # passe 2: so2_4096_pca de cada (split, pct)
            f = fmap(x.to(dev))
            for k, (mu, V) in pca.items(): F[k][gid] = E.so2_vector(f, mu, V, 4096)
        print(f"[pass2] {time.time()-t0:.0f}s", flush=True)
    for k in todo: np.save(out.with_name(f"{out.stem}_so2_s{k[0]}_p{k[1]}.npy"), F[k].numpy())   # cache: passe 2 custa ~75 min
    for k in todo: run_score(*k, "so2_4096_pca", F[k].numpy(), {"C": C, "n_px": cfg["n_px"], "pca_pixel_seed": "indice global da imagem"})

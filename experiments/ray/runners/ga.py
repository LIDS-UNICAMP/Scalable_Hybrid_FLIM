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

"""Runner `ga` — um YAML de GA vira um subprocesso por dataset.

    python -m experiments.ray.launch experiments/ga/<tipo>.yaml [--dry-run]

Entradas (`runner_args.entry`): ga_search.modehb.run_search,
ga_search.hmodehb.run_hsearch e ga_search.hmodehb.growth_chain. Nada vai na linha
de comando: `overrides` vira `--set chave=valor` (o parse e o `_set_dotted` do
proprio GA, valor em YAML), `runner_args.gset` vira `--gset`, `output.work_dir`
(com `{dataset}` e `{name}`) vira o output_dir/--out e o env do filho (GPU, threads,
`runner_args.env`) e montado aqui. Os YAMLs herdam (`yaml_s:`) de experiments/ga/_base/. Os datasets sao repartidos pelas
`resources.gpu_ids` (so 2 e 3, o schema recusa o resto); cada GPU roda os seus em
fila, um por vez. stdout+stderr de cada job vao para
`<output.log_dir>/<name>_<dataset>.log` (append).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from core.constants import OMP_ENV_VAR, PROJECT_ROOT
from experiments.constants import CUDA_ENV_VAR
from experiments.ray.runners.spifil_dense import _log_path, _tail
from experiments.ray.schema import GA_ENTRIES, Experiment


def _val(value) -> str:
    """Lado direito do --set: o GA le em YAML, e JSON e YAML ([1, 3], false, null)."""
    return value if isinstance(value, str) else json.dumps(value)


def build_cmd(exp: Experiment, dataset: str) -> list[str]:
    """O comando de UM dataset. Pura: e o que o --dry-run imprime."""
    args = exp.runner_args
    device = args.get("device", "cuda")
    out = exp.output.work_dir.format(dataset=dataset, name=exp.name)
    sets = {**exp.overrides, "wandb.enabled": exp.wandb.enabled}
    if exp.wandb.enabled and exp.wandb.project:
        sets["wandb.project"] = exp.wandb.project
    cmd = [args.get("python", sys.executable), "-m", args["entry"], "--dataset", dataset,
           "--seed", str(args.get("seed", 42))]
    if args.get("timeout"):
        cmd = ["timeout", str(args["timeout"]), *cmd]
    if args["entry"] == GA_ENTRIES[2]:  # growth_chain: config, device e saida sao flags proprias
        cmd += ["--growth-config", args["config"], "--device", device, "--out", out]
        for key, value in (args.get("gset") or {}).items():
            cmd += ["--gset", f"{key}={_val(value)}"]
    else:
        cmd += ["--config", args["config"]]
        if "arm" in args:
            cmd += ["--arm", str(args["arm"])]
        sets.update(device=device, output_dir=out)
    for key, value in sets.items():
        cmd += ["--set", f"{key}={_val(value)}"]
    return cmd


def build_env(exp: Experiment, gpu_id: int) -> dict[str, str]:
    """So o que muda em relacao ao os.environ do launcher (e o que o --dry-run mostra)."""
    threads = str(exp.resources.cpus_per_experiment)
    cpu = exp.runner_args.get("device") == "cpu"
    return {
        **{key: str(value) for key, value in (exp.runner_args.get("env") or {}).items()},
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # depois do env: indice 2/3 = GPU fisica, sempre
        CUDA_ENV_VAR: "" if cpu else str(gpu_id),
        # o GA reescreve OMP/MKL/OPENBLAS a partir de MODEHB_THREADS (_cap_cpu_threads)
        "MODEHB_THREADS": threads, OMP_ENV_VAR: threads,
        "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
    }


def _run_one(exp: Experiment, dataset: str, gpu_id: int) -> dict:
    name = f"{exp.name}_{dataset}"
    log = _log_path(exp, name)
    cmd = build_cmd(exp, dataset)
    print(f"[ga] {name}: gpu={gpu_id} device={exp.runner_args.get('device', 'cuda')} log={log}",
          flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env={**os.environ, **build_env(exp, gpu_id)},
                              stdout=fh, stderr=subprocess.STDOUT)
    row = {"run_name": name, "gpu_id": gpu_id, "returncode": proc.returncode}
    if proc.returncode == 0:
        row["status"] = "ok"
    else:
        row["status"] = "timeout" if proc.returncode == 124 else "error"
        row["error"] = f"returncode={proc.returncode}, log: {log}\n{_tail(log)}"
    print(f"[ga] {name}: {row['status']} (returncode {proc.returncode})", flush=True)
    return row


def run(exp: Experiment, dry_run: bool = False, fail_fast: bool = False) -> list[dict]:
    """Datasets repartidos pelas GPUs; cada GPU em fila. `fail_fast` para a fila da GPU."""
    gpus = exp.resources.gpu_ids
    queues: dict[int, list[str]] = {gpu: [] for gpu in gpus}
    for i, dataset in enumerate(exp.runner_args["datasets"]):
        queues[gpus[i % len(gpus)]].append(dataset)
    if dry_run:
        for gpu, datasets in queues.items():
            for dataset in datasets:
                env = " ".join(f"{k}={v}" for k, v in build_env(exp, gpu).items())
                print(f"[ga dry-run] {exp.name}_{dataset}\n  env: {env}\n"
                      f"  cmd: {shlex.join(build_cmd(exp, dataset))}")
        return []

    def drain(gpu: int) -> list[dict]:
        rows = []
        for dataset in queues[gpu]:
            rows.append(_run_one(exp, dataset, gpu))
            if fail_fast and rows[-1]["status"] != "ok":
                break
        return rows

    with ThreadPoolExecutor(len(gpus)) as pool:
        return [row for rows in pool.map(drain, gpus) for row in rows]

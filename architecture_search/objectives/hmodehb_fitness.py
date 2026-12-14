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
"""HMODEHB fitness v2: quality = clip(kappa ORIG), objectives with fixed FLOPs bounds."""
from __future__ import annotations

import math
from typing import Optional, Sequence

from architecture_search.objectives import kappa_flops

VERSION = "fitness_v2"
FLOPS_BOUNDS = (1e6, 1e11)


class NonFiniteFitness(RuntimeError):
    """Embedding ou loss nao finitos: o candidato falha com reason=nan."""


def objectives(result: dict):
    """[f0, f1] com os limites fixos (falha -> [1, 1])."""
    return kappa_flops.objectives(result, False, {"flops_lo": FLOPS_BOUNDS[0], "flops_hi": FLOPS_BOUNDS[1]})


def quality_of(kappa: float) -> float:
    if kappa is None or not math.isfinite(float(kappa)):
        raise NonFiniteFitness(f"kappa nao finito: {kappa}")
    return float(min(max(float(kappa), 0.0), 1.0))


# chaves do resultado do Evaluator historico que sao so diagnostico -> aux
_AUX_FROM_BASE = ("quality_label_free", "fitness_macro_f1", "fitness_balanced_acc", "wise_kappas", "metrics",
                  "collapse_multiplier", "ssl_final_loss", "quality_raw")


def finalize(base: dict, *, kappa: float, nonfinite: bool = False, aux_extra: Optional[dict] = None,
             alphas: Sequence[float] = ()) -> dict:
    """Resultado v2 a partir do resultado do ``run_search.Evaluator``.

    ``quality`` = clip(kappa ORIG) SEM multiplicador de colapso; colapso total so vira flag.
    As chaves que o ``Evaluator.__call__`` historico le continuam presentes (quality_raw = quality,
    collapse_multiplier = 1.0); os valores antigos vao para ``aux``."""
    if nonfinite:
        raise NonFiniteFitness("embedding nao finito na fitness (svm_fitness.nonfinite)")
    loss = base.get("ssl_final_loss")
    if loss is not None and not math.isfinite(float(loss)):
        raise NonFiniteFitness(f"loss SSL final nao finita: {loss}")
    q = base.get("quality") if kappa is None else quality_of(kappa)     # None: label-free, sem SVM
    aux = {k: base.get(k) for k in _AUX_FROM_BASE if k in base}
    aux["quality_legacy"] = base.get("quality")
    wk = base.get("wise_kappas") or {}
    if wk:
        a0 = wk.get("0.0", wk.get("0"))
        aux["kappa_val_alpha0"] = None if a0 is None else float(a0)
    aux.update(aux_extra or {})
    col = base.get("collapse") or {}
    out = {k: v for k, v in base.items() if k not in ("quality_label_free", "fitness_macro_f1",
                                                       "fitness_balanced_acc", "wise_kappas", "metrics")}
    out.update(quality=q, quality_raw=q, collapse_multiplier=1.0, fitness_kappa=None if kappa is None else float(kappa),
               kappa_val_orig=None if kappa is None else float(kappa), fitness_version=VERSION,
               collapse_total=bool(col.get("total", False)), collapse_dimensional=bool(col.get("dimensional", False)),
               aux=aux)
    return out


# ────────────────────────────────────────────────────────────────── regua em TODA decisao
# A1b (17/11): o fitness, o WiSE e a calibracao historicos decidiam por cov_head+StandardScaler enquanto o
# reportado e ORIG (rho(val COV, teste ORIG) = 0,09; o alpha do WiSE escolhido pelo COV piora o ORIG em 5/11).
# Aqui cada leitura SVM que DECIDE algo (alpha do WiSE e kappa final; selecao, promocao, calibracao e
# extensao leem ``quality``/F, derivados dela) carrega um carimbo ``ruler_sig``; o controller recusa
# (RulerViolation, fatal, nada gravado) qualquer resultado com carimbo diferente da regua da assinatura.
RULER_KEYS = ("readout", "C", "scaler", "whiten", "tta", "kappa_weight", "solver", "max_train")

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

"""grid.py — produto cartesiano da secao `grid` do experiment YAML.

Uma chamada, `build(exp)`, devolve `(celulas, puladas)`: o que vai para a fila
do Ray e o que nao vai, cada pulada com o motivo escrito por extenso para o
manifesto.

Um eixo omitido no YAML (``None`` em `schema.Grid`) cai no default, que e o
conjunto de valores validos daquele eixo declarado em `schema.py:40-43`. Nao ha
tabela de default por metodo em disco; quando houver, e essa a linha que muda.

Absorve as 3 copias de `build_experiment_grid` / `validate_experiment` /
`validate_output_dir` de `scripts/{distillation,distillation_conv,
autoencoder_flim,classification_flim}_ray.py`. As copias tinham de 3 a 5 `for`
aninhados; aqui e `itertools.product`, um `for` so.

Nao ha `_log` aqui: as copias imprimiam cada pulo la dentro e cada uma tinha o
proprio `_log`. O motivo ja viaja no registro de pulada — quem imprime e o
launcher, um lugar so.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

from core.constants import NUM_CLASSES
from infrastructure.constants import DATASET_LONG_TO_SHORT, WRITE_TEST_FILENAME
from infrastructure.ray import paths
from infrastructure.ray.schema import DATASETS, INITS, PERCENTAGES, SPLITS, Experiment
from infrastructure.ray.skip import should_skip


@dataclass(frozen=True)
class Cell:
    """Uma celula da grade, com todo caminho ja resolvido e existente."""

    dataset: str
    split: int
    percentage: int
    init: str
    run_name: str
    num_classes: int
    dataset_config: str
    model_config: str
    arch_json: str
    flim_weights_path: str


def build(exp: Experiment) -> tuple[list[Cell], list[dict]]:
    """Expande a grade e valida cada celula antes de deixar entrar na fila."""
    cells: list[Cell] = []
    skipped: list[dict] = []
    # spifil_dense: o eixo `init` sao as chaves de runner_args.configs (e1/e2/e3)
    configs = exp.runner_args.get("configs") if exp.runner == "spifil_dense" else None
    pending_of = exp.runner_args.get("only_pending_of")
    if pending_of:
        from infrastructure.ray.schema import load
        pending_of = load(os.path.join(paths.PROJECT_ROOT, pending_of))

    for dataset, split, pct, init in itertools.product(
        exp.grid.datasets or list(DATASETS),
        exp.grid.splits or list(SPLITS),
        exp.grid.percentages or list(PERCENTAGES),
        exp.grid.init or list(configs or INITS),
    ):
        # `method`/`runner` sao keyword-only e obrigatorios: a formula do nome
        # e a HISTORICA da familia, e familia errada = diretorio de peso errado.
        if configs:
            run_name = _dense_name(configs[init], dataset, split, pct)
        else:
            run_name = paths.run_name(exp.name, dataset, split, pct, init,
                                      method=exp.method, runner=exp.runner)
        axes = {
            "run_name": run_name,
            "dataset": dataset,
            "split": split,
            "percentage": pct,
            "init": init,
        }

        try:
            cell = _cell(exp, dataset, split, pct, init, run_name)
        except FileNotFoundError as exc:
            skipped.append({**axes, "status": "skipped", "reason": str(exc)})
            continue

        done, why = should_skip(
            run_name,
            exp.skip,
            exp.output.work_dir,
            exp.wandb.entity,
            exp.wandb.project,
        )
        if done:
            skipped.append({**axes, "status": "skipped_existing", "reason": why})
            continue
        if pending_of:
            old = _dense_name(pending_of.runner_args["configs"][init], dataset, split, pct)
            done, why = should_skip(old, "state", pending_of.output.work_dir)
            if done:
                skipped.append({**axes, "status": "skipped_existing",
                                "reason": f"only_pending_of: {why}"})
                continue

        cells.append(cell)

    return cells, skipped


def _dense_name(config: str, dataset: str, split: int, pct: int) -> str:
    """Nome da celula spifil_dense = `cell_name` do modulo (a pasta que ele grava)."""
    import yaml
    from methods.spifil_dense_growth_module import cell_name
    with open(os.path.join(paths.PROJECT_ROOT, config), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("grid", {})["percentage"] = pct
    return cell_name(cfg, DATASET_LONG_TO_SHORT[dataset], split)


def validate_output_dir(work_dir: str) -> tuple[bool, str]:
    """(ok, motivo) — cria `work_dir` e prova que da para escrever nele.

    Escreve e apaga um arquivo de verdade, em vez de perguntar ao `os.access`:
    montagem de rede so-leitura responde que da e falha na hora do checkpoint.
    """
    try:
        os.makedirs(work_dir, exist_ok=True)
        test = os.path.join(work_dir, WRITE_TEST_FILENAME)
        with open(test, "w") as fh:
            fh.write("ok")
        os.remove(test)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def _cell(
    exp: Experiment, dataset: str, split: int, pct: int, init: str, run_name: str
) -> Cell:
    """Monta a celula; levanta FileNotFoundError no primeiro caminho ausente."""
    arch_json = paths.arch_json(dataset, split)
    weights = paths.flim_weights_path(dataset, split)

    split_json = paths.split_json(dataset, split, pct)
    if not os.path.isfile(split_json):
        raise FileNotFoundError(f"split JSON ausente, esperado em: {split_json}")

    # Peso FLIM so e insumo de quem inicializa com FLIM; para xavier/he/random a
    # ausencia do diretorio nao e motivo de pulo.
    if init == "flim":
        if not os.path.isfile(arch_json):
            raise FileNotFoundError(f"arch JSON ausente, esperado em: {arch_json}")
        if not os.path.isdir(weights):
            raise FileNotFoundError(f"pesos FLIM ausentes, esperados em: {weights}")

    return Cell(
        dataset=dataset,
        split=split,
        percentage=pct,
        init=init,
        run_name=run_name,
        num_classes=NUM_CLASSES[DATASET_LONG_TO_SHORT[dataset]],
        dataset_config=paths.dataset_config(dataset, split),
        model_config=(exp.runner_args["configs"][init] if exp.runner == "spifil_dense"
                      else paths.model_config(exp.method, init, dataset, split)),
        arch_json=arch_json,
        flim_weights_path=weights,
    )

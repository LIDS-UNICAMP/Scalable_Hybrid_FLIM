# Scalable_Hybrid_FLIM

SPiFiL/FLIM encoders: training, evaluation (original SVM readout), architecture search (GA) and growth.
Install: see [INSTALL.md](INSTALL.md) (uv or conda, Python 3.11, PyTorch CUDA 12.x, pyift wheel). Migration from the old layout: [docs/MIGRATION_REPORT.md](docs/MIGRATION_REPORT.md).

## Layout (depth 2)

```
training/              train.py (LightningCLI), runners/ray_train.py, run_metadata_callback.py
evaluation/            readouts/ (svm, mlp, classical), evaluators/, runners/ (ray_eval, ray_queue)
architecture_search/   strategies/{modehb,lemonade,pnas_cs,hmodehb,pymoo_ga,progressive_nas,abstract_init}, scaling/, queue.py
architecture_growth/   runners/ (ray_growth, ray_spifil_dense), strategies/ (progressive, dense_growth)
architectures/         spifil/ (old flim), backbones/
methods/               autoencoder, classification, distillation, lejepa, ijepa_grow, transformer
core/                  data, losses, blocks, svm.py, embedding.py, dataset_paths.py
infrastructure/        ray/ (launch, schema, grid, paths, skip, scheduler, preflight, execution_state), constants.py
experiments/           YAMLs: training/ (lightning/ = old configs/), evaluation/, architecture_growth/, architecture_search/{launch,search_spaces}
analysis/              plots, stats, universal_model_ga/
tools/                 ckpt/, oneoff/, gen_configs.py
docs/                  MIGRATION_REPORT.md, history/
```

## How to run

### Setup (once per shell)

```bash
cd /dados/home/moliveira/Scalable_Hybrid_FLIM
conda activate scalable_FLIM
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # needed by PIL (GLIBCXX_3.4.29)
```

GPUs: only 2 and 3 on Athena. Ray YAMLs pin them via `resources.gpu_ids`; the GA via the `gpu2.yaml` base.

### 1. Train

One run (LightningCLI, three configs: defaults, dataset split, model):

```bash
python training/train.py fit \
  --config experiments/training/lightning/default.yaml \
  --config experiments/training/lightning/dataset/helminth-eggs/split_1.yaml \
  --config experiments/training/lightning/model/autoencoder/flim/helminth-eggs/split_1.yaml
```

A grid of runs (Ray, `runner: train`):

```bash
python -m infrastructure.ray.launch experiments/training/distillation/all_init_flim.yaml --dry-run   # plan only
python -m infrastructure.ray.launch experiments/training/distillation/all_init_flim.yaml             # run
```

### 2. Evaluate (Ray, `runner: eval`)

```bash
python -m infrastructure.ray.launch experiments/evaluation/autoencoder/eval_svm_disc_a2_w64.yaml --dry-run
python -m infrastructure.ray.launch experiments/evaluation/autoencoder/eval_svm_disc_a2_w64.yaml
```

### 3. Architecture search (GA, standalone, no Ray)

One strategy, one dataset, one seed:

```bash
python -m architecture_search.strategies.modehb.run_search --config experiments/architecture_search/runs/modehb_v4_flowers_s42.yaml
python -m architecture_search.strategies.lemonade.run --config experiments/architecture_search/runs/lemonade_v3_flowers_s42.yaml
python -m architecture_search.strategies.pnas_cs.run --config experiments/architecture_search/runs/pnas_cs_v4_flowers_s42.yaml
python -m architecture_search.strategies.hmodehb.run_hsearch --config experiments/architecture_search/runs/hmodehb_A_flowers_s42.yaml
```

Each run YAML inherits its search space (`yaml_s:`) and sets `dataset`, `seed`, `resume`
(and `arm` for H-MODEHB) at the top level; key overrides go in the YAML (`overrides:` mapping).
Each strategy refuses a YAML meant for another (e.g. a `lemonade:` config on plain MO-DEHB).

All datasets of a search, one after another (queue without Ray, `runner: ga`):

```bash
python -m infrastructure.ray.launch experiments/architecture_search/launch/modehb_v3_smoke.yaml --dry-run
python -m infrastructure.ray.launch experiments/architecture_search/launch/modehb_v3.yaml
```

Smoke (CPU, short budget): any `experiments/architecture_search/launch/*_smoke.yaml`.

### 4. Architecture growth (Ray, `runner: growth` / `spifil_dense`)

```bash
python -m infrastructure.ray.launch experiments/architecture_growth/autoencoder/growth_disc_bp01c1280.yaml --dry-run
python -m infrastructure.ray.launch experiments/architecture_growth/autoencoder/growth_disc_bp01c1280.yaml
```

### Launcher options

`python -m infrastructure.ray.launch <yaml> [--dry-run]`; `fail_fast` and `resources.gpu_ids` live in the YAML.

### Check the refactor

```bash
python -m pytest -q tests/modehb/test_modehb.py tests/modehb/test_pnas_cs.py tests/modehb/test_lemonade.py tests/ray
```

## Where do I...

1. **Train?** `training/train.py`; Ray grids via `training/runners/ray_train.py` (`runner: train`).
2. **Evaluate?** `evaluation/evaluators/` (`unified_eval.py`, `growth_stages.py`, ...); readouts in `evaluation/readouts/`; the single SVM is `core/svm.py`.
3. **Implement a new GA?** New package `architecture_search/strategies/<name>/` with a `run.py` taking `--config`; YAML in `experiments/architecture_search/search_spaces/`.
4. **Change objectives / decision?** `architecture_search/objectives/` (kappa_flops, hmodehb_fitness), `metrics/` (profile, svm_fitness), `decision/` (pareto, constraints), `selection/` (promotion).
5. **Implement growth?** `architecture_growth/strategies/`; Ray runner in `architecture_growth/runners/`.
6. **Add an architecture?** `architectures/spifil/` (SPiFiL) or `architectures/backbones/`.
7. **Add a training method?** `methods/<name>/` (LightningModule), config in `experiments/training/lightning/`.
8. **Configure an experiment?** One YAML under `experiments/<operation>/`; never new argparse flags (only `--config`).
9. **Find infrastructure?** `infrastructure/ray/` (launcher, grid, preflight, scheduler) and `infrastructure/constants.py`; dataset paths in `core/dataset_paths.py`.

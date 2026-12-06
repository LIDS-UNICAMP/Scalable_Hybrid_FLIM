# Migration report (refactor of 2026-12)

Generated from `git status --porcelain=v1 -M` (renames were made with `git mv`, so they are staged). Nothing new was staged for this report.

## Area map

| Old | New |
|---|---|
| `train.py`, `src/modules`, `experiments/ray/train*` | `training/` (`train.py`, `runners/ray_train.py`, `run_metadata_callback.py`) |
| `eval/`, `src/evaluate` | `evaluation/` (`readouts/`, `evaluators/`, `runners/ray_eval.py`, `runners/ray_queue.py`) |
| `ga_search/` | `architecture_search/` (`strategies/<name>/`, `scaling/`, `queue.py`) |
| `ga_search/backbones` | `architectures/backbones` |
| `flim/` | `architectures/spifil` |
| `src/models`, growth code | `architecture_growth/` (`runners/`, `strategies/`) |
| `config.py` | `core/dataset_paths.py` |
| `experiments/ray` | `infrastructure/ray` |
| `configs/` | `experiments/training/lightning` and `experiments/training/*` |
| `experiments/{autoencoder,ga,distillation,ijepa_grow,lejepa}` | `experiments/{training,evaluation,architecture_growth,architecture_search}` |
| `ga_search/config` | `experiments/architecture_search/search_spaces` |
| `universal_model_ga/` | `analysis/universal_model_ga/` |
| `experiments/{ckpt,oneoff}` | `tools/{ckpt,oneoff}` |

## Config and data renames (by directory)

| Old dir | New dir | Files |
|---|---|---|
| `configs/data` | `experiments/training/lightning` | 48 |
| `configs/dataset` | `experiments/training/lightning` | 9 |
| `configs/default.yaml` | `experiments/training/lightning` | 1 |
| `configs/eval` | `experiments/training/lightning` | 2 |
| `configs/fine_tune` | `experiments/training/lightning` | 56 |
| `configs/model` | `experiments/training/lightning` | 113 |
| `configs/organize_datasets.yaml` | `experiments/training/lightning` | 1 |
| `configs/wandb_update` | `experiments/training/lightning` | 2 |
| `experiments/autoencoder` | `experiments/architecture_growth/autoencoder` | 127 |
| `experiments/autoencoder` | `experiments/evaluation/autoencoder` | 503 |
| `experiments/autoencoder` | `experiments/training/autoencoder` | 1 |
| `experiments/classification` | `experiments/training/classification` | 1 |
| `experiments/distillation` | `experiments/evaluation/distillation` | 4 |
| `experiments/distillation` | `experiments/training/distillation` | 16 |
| `experiments/ga` | `experiments/architecture_search/launch` | 23 |
| `experiments/ijepa_grow` | `experiments/architecture_growth/ijepa_grow` | 4 |
| `experiments/ijepa_grow` | `experiments/evaluation/ijepa_grow` | 4 |
| `experiments/lejepa` | `experiments/evaluation/lejepa` | 1 |
| `experiments/lejepa` | `experiments/training/lejepa` | 3 |
| `experiments/oneoff` | `tools/oneoff` | 1 |
| `ga_search/abstract_init` | `architecture_search/strategies/abstract_init` | 1 |
| `ga_search/config` | `experiments/architecture_search/search_spaces` | 168 |
| `ga_search/modehb` | `architecture_search/strategies/modehb` | 1 |
| `ga_search/README.md` | `architecture_search/README.md` | 1 |
| `universal_model_ga/config` | `analysis/universal_model_ga/config` | 1 |
| `universal_model_ga/.gitignore` | `analysis/universal_model_ga` | 1 |
| `universal_model_ga/inputs` | `analysis/universal_model_ga/inputs` | 16 |
| `universal_model_ga/reports` | `analysis/universal_model_ga/reports` | 11 |
| `universal_model_ga/SOURCES.md` | `analysis/universal_model_ga` | 1 |

## Python renames

| Old | New |
|---|---|
| `config.py` | `core/dataset_paths.py` |
| `eval/classical_classifiers.py` | `evaluation/readouts/classical_classifiers.py` |
| `eval/constants.py` | `evaluation/constants.py` |
| `eval/eval_plotter.py` | `evaluation/eval_plotter.py` |
| `eval/flim_transformer.py` | `evaluation/evaluators/flim_transformer.py` |
| `eval/growth_stages.py` | `evaluation/evaluators/growth_stages.py` |
| `eval/__init__.py` | `evaluation/__init__.py` |
| `eval/__main__.py` | `evaluation/__main__.py` |
| `eval/mlp.py` | `evaluation/readouts/mlp.py` |
| `eval/ray_queue.py` | `evaluation/runners/ray_queue.py` |
| `eval/svm.py` | `evaluation/readouts/svm.py` |
| `eval/svm_variants/eval_autoencoder.py` | `evaluation/evaluators/svm_variants/eval_autoencoder.py` |
| `eval/svm_variants/eval_avg_pooling_48d.py` | `evaluation/evaluators/svm_variants/eval_avg_pooling_48d.py` |
| `eval/svm_variants/eval_svm_flim_flatten.py` | `evaluation/evaluators/svm_variants/eval_svm_flim_flatten.py` |
| `eval/svm_variants/__init__.py` | `evaluation/evaluators/svm_variants/__init__.py` |
| `eval/svm_variants/svm_classification_flim.py` | `evaluation/evaluators/svm_variants/svm_classification_flim.py` |
| `eval/svm_variants/svm_distillation_conv.py` | `evaluation/evaluators/svm_variants/svm_distillation_conv.py` |
| `eval/svm_variants/svm_distillation.py` | `evaluation/evaluators/svm_variants/svm_distillation.py` |
| `eval/svm_variants/svm_distill_with_projection.py` | `evaluation/evaluators/svm_variants/svm_distill_with_projection.py` |
| `eval/svm_variants/svm_flim_residual.py` | `evaluation/evaluators/svm_variants/svm_flim_residual.py` |
| `eval/svm_variants/svm_ijepa.py` | `evaluation/evaluators/svm_variants/svm_ijepa.py` |
| `eval/svm_variants/svm_real_flim.py` | `evaluation/evaluators/svm_variants/svm_real_flim.py` |
| `eval/tsne.py` | `evaluation/tsne.py` |
| `eval/unified_eval.py` | `evaluation/evaluators/unified_eval.py` |
| `eval/wandb_resolver.py` | `evaluation/wandb_resolver.py` |
| `experiments/ckpt/__init__.py` | `tools/ckpt/__init__.py` |
| `experiments/ckpt/strip_teacher_from_ckpt.py` | `tools/ckpt/strip_teacher_from_ckpt.py` |
| `experiments/ckpt/strip_teacher_only.py` | `tools/ckpt/strip_teacher_only.py` |
| `experiments/ckpt/validate_stripped.py` | `tools/ckpt/validate_stripped.py` |
| `experiments/ckpt/verify_finetune.py` | `tools/ckpt/verify_finetune.py` |
| `experiments/constants.py` | `infrastructure/constants.py` |
| `experiments/gen_configs.py` | `tools/gen_configs.py` |
| `experiments/__init__.py` | `infrastructure/__init__.py` |
| `experiments/oneoff/check_distill_conv_status.py` | `tools/oneoff/check_distill_conv_status.py` |
| `experiments/oneoff/__init__.py` | `tools/oneoff/__init__.py` |
| `experiments/oneoff/retry_protozoan_experiment.py` | `tools/oneoff/retry_protozoan_experiment.py` |
| `experiments/ray/execution_state.py` | `infrastructure/ray/execution_state.py` |
| `experiments/ray/gpu_slot_scheduler.py` | `infrastructure/ray/scheduler.py` |
| `experiments/ray/grid.py` | `infrastructure/ray/grid.py` |
| `experiments/ray/__init__.py` | `infrastructure/ray/__init__.py` |
| `experiments/ray/launch.py` | `infrastructure/ray/launch.py` |
| `experiments/ray/paths.py` | `infrastructure/ray/paths.py` |
| `experiments/ray/preflight.py` | `infrastructure/ray/preflight.py` |
| `experiments/ray/runners/eval.py` | `evaluation/runners/ray_eval.py` |
| `experiments/ray/runners/ga.py` | `architecture_search/queue.py` |
| `experiments/ray/runners/growth.py` | `architecture_growth/runners/ray_growth.py` |
| `experiments/ray/runners/__init__.py` | `training/runners/__init__.py` |
| `experiments/ray/runners/spifil_dense.py` | `architecture_growth/runners/ray_spifil_dense.py` |
| `experiments/ray/runners/train.py` | `training/runners/ray_train.py` |
| `experiments/ray/schema.py` | `infrastructure/ray/schema.py` |
| `experiments/ray/skip.py` | `infrastructure/ray/skip.py` |
| `experiments/run_metadata_callback.py` | `training/run_metadata_callback.py` |
| `flim/arch.py` | `architectures/spifil/arch.py` |
| `flim/build.py` | `architectures/spifil/build.py` |
| `flim/constants.py` | `architectures/spifil/constants.py` |
| `flim/encoder.py` | `architectures/spifil/encoder.py` |
| `flim/flim_residual_encoder.py` | `architectures/spifil/flim_residual_encoder.py` |
| `flim/__init__.py` | `architectures/spifil/__init__.py` |
| `flim/progressive.py` | `architecture_growth/strategies/progressive.py` |
| `flim/pyift_strategy.py` | `architectures/spifil/pyift_strategy.py` |
| `flim/spifil_a3.py` | `architectures/spifil/spifil_a3.py` |
| `flim/spifil.py` | `architectures/spifil/spifil.py` |
| `flim/weights.py` | `architectures/spifil/weights.py` |
| `ga_search/abstract_init/base.py` | `architecture_search/strategies/abstract_init/base.py` |
| `ga_search/abstract_init/genomes.py` | `architecture_search/strategies/abstract_init/genomes.py` |
| `ga_search/abstract_init/__init__.py` | `architecture_search/strategies/abstract_init/__init__.py` |
| `ga_search/abstract_init/run_ablation.py` | `architecture_search/strategies/abstract_init/run_ablation.py` |
| `ga_search/abstract_init/spifil0.py` | `architecture_search/strategies/abstract_init/spifil0.py` |
| `ga_search/abstract_init/spifil1.py` | `architecture_search/strategies/abstract_init/spifil1.py` |
| `ga_search/abstract_init/spifil2.py` | `architecture_search/strategies/abstract_init/spifil2.py` |
| `ga_search/abstract_init/spifil3.py` | `architecture_search/strategies/abstract_init/spifil3.py` |
| `ga_search/analyze_laws.py` | `architecture_search/scaling/analyze_laws.py` |
| `ga_search/backbones/budget.py` | `architectures/backbones/budget.py` |
| `ga_search/backbones/build.py` | `architectures/backbones/build.py` |
| `ga_search/backbones/checkpoint.py` | `architectures/backbones/checkpoint.py` |
| `ga_search/backbones/family.py` | `architectures/backbones/family.py` |
| `ga_search/backbones/__init__.py` | `architectures/backbones/__init__.py` |
| `ga_search/backbones/morphisms.py` | `architectures/backbones/morphisms.py` |
| `ga_search/backbones/morphisms_v3.py` | `architectures/backbones/morphisms_v3.py` |
| `ga_search/backbones/preservation.py` | `architectures/backbones/preservation.py` |
| `ga_search/backbones/spec.py` | `architectures/backbones/spec.py` |
| `ga_search/constants.py` | `architecture_search/constants.py` |
| `ga_search/data.py` | `architecture_search/strategies/pymoo_ga/data.py` |
| `ga_search/derived.py` | `architecture_search/strategies/pymoo_ga/derived.py` |
| `ga_search/evaluate.py` | `architecture_search/strategies/pymoo_ga/evaluate.py` |
| `ga_search/hmodehb/bk.py` | `architecture_search/strategies/hmodehb/bk.py` |
| `ga_search/hmodehb/fitness_v2.py` | `architecture_search/strategies/hmodehb/fitness_v2.py` |
| `ga_search/hmodehb/growth_chain.py` | `architecture_search/strategies/hmodehb/growth_chain.py` |
| `ga_search/hmodehb/growth_test_channel.py` | `architecture_search/strategies/hmodehb/growth_test_channel.py` |
| `ga_search/hmodehb/hevaluate.py` | `architecture_search/strategies/hmodehb/hevaluate.py` |
| `ga_search/hmodehb/hsearch.py` | `architecture_search/strategies/hmodehb/hsearch.py` |
| `ga_search/hmodehb/__init__.py` | `architecture_search/strategies/hmodehb/__init__.py` |
| `ga_search/hmodehb/integrity.py` | `architecture_search/strategies/hmodehb/integrity.py` |
| `ga_search/hmodehb/run_hsearch.py` | `architecture_search/strategies/hmodehb/run_hsearch.py` |
| `ga_search/hmodehb/so2_head.py` | `architecture_search/strategies/hmodehb/so2_head.py` |
| `ga_search/modehb/embedding_eval.py` | `architecture_search/strategies/modehb/embedding_eval.py` |
| `ga_search/modehb/external_seed.py` | `architecture_search/strategies/modehb/external_seed.py` |
| `ga_search/modehb/__init__.py` | `architecture_search/strategies/modehb/__init__.py` |
| `ga_search/modehb/init.py` | `architecture_search/strategies/modehb/init.py` |
| `ga_search/modehb/lemonade.py` | `architecture_search/strategies/lemonade/lemonade.py` |
| `ga_search/modehb/local_ae.py` | `architecture_search/strategies/modehb/local_ae.py` |
| `ga_search/modehb/modehb.py` | `architecture_search/strategies/modehb/modehb.py` |
| `ga_search/modehb/monitor_report.py` | `architecture_search/strategies/modehb/monitor_report.py` |
| `ga_search/modehb/ops_norm_act.py` | `architecture_search/strategies/modehb/ops_norm_act.py` |
| `ga_search/modehb/pnas_cs.py` | `architecture_search/strategies/pnas_cs/pnas_cs.py` |
| `ga_search/modehb/pooling_head.py` | `architecture_search/strategies/modehb/pooling_head.py` |
| `ga_search/modehb/regularizers.py` | `architecture_search/strategies/modehb/regularizers.py` |
| `ga_search/modehb/restart_between_jobs.py` | `architecture_search/strategies/modehb/restart_between_jobs.py` |
| `ga_search/modehb/run_search.py` | `architecture_search/strategies/modehb/run_search.py` |
| `ga_search/modehb/so2_readout.py` | `architecture_search/strategies/modehb/so2_readout.py` |
| `ga_search/modehb/softhebb.py` | `architecture_search/strategies/modehb/softhebb.py` |
| `ga_search/modehb/spifil_oom.py` | `architecture_search/strategies/modehb/spifil_oom.py` |
| `ga_search/modehb/spifil_ops.py` | `architecture_search/strategies/modehb/spifil_ops.py` |
| `ga_search/modehb/ssl_trainers.py` | `architecture_search/strategies/modehb/ssl_trainers.py` |
| `ga_search/modehb/strata.py` | `architecture_search/strategies/modehb/strata.py` |
| `ga_search/modehb/supervised_fitness.py` | `architecture_search/strategies/modehb/supervised_fitness.py` |
| `ga_search/modehb/svm_on_demand.py` | `architecture_search/strategies/modehb/svm_on_demand.py` |
| `ga_search/modehb/wandb_logger.py` | `architecture_search/strategies/modehb/wandb_logger.py` |
| `ga_search/modehb/watchdog.py` | `architecture_search/strategies/modehb/watchdog.py` |
| `ga_search/plot_laws.py` | `architecture_search/scaling/plot_laws.py` |
| `ga_search/prepare_multires_grid.py` | `architecture_search/prepare_multires_grid.py` |
| `ga_search/progressive_cost.py` | `architecture_search/strategies/progressive_nas/progressive_cost.py` |
| `ga_search/progressive_cpu.py` | `architecture_search/strategies/progressive_nas/progressive_cpu.py` |
| `ga_search/progressive_data.py` | `architecture_search/strategies/progressive_nas/progressive_data.py` |
| `ga_search/progressive_dbcv.py` | `architecture_search/strategies/progressive_nas/progressive_dbcv.py` |
| `ga_search/progressive_genetics.py` | `architecture_search/strategies/progressive_nas/progressive_genetics.py` |
| `ga_search/progressive_logging.py` | `architecture_search/strategies/progressive_nas/progressive_logging.py` |
| `ga_search/progressive_metrics.py` | `architecture_search/strategies/progressive_nas/progressive_metrics.py` |
| `ga_search/progressive_monitor.py` | `architecture_search/strategies/progressive_nas/progressive_monitor.py` |
| `ga_search/progressive.py` | `architecture_search/strategies/progressive_nas/progressive.py` |
| `ga_search/progressive_runtime.py` | `architecture_search/strategies/progressive_nas/progressive_runtime.py` |
| `ga_search/progressive_spifil_memory.py` | `architecture_search/strategies/progressive_nas/progressive_spifil_memory.py` |
| `ga_search/run_ga.py` | `architecture_search/strategies/pymoo_ga/run_ga.py` |
| `ga_search/run_scaling.py` | `architecture_search/scaling/run_scaling.py` |
| `ga_search/space.py` | `architecture_search/strategies/pymoo_ga/space.py` |
| `ga_search/spifil_ext.py` | `architecture_search/strategies/pymoo_ga/spifil_ext.py` |
| `ga_search/spifil_residual.py` | `architecture_search/strategies/pymoo_ga/spifil_residual.py` |
| `src/evaluate/svm_spifil_dense.py` | `evaluation/evaluators/svm_spifil_dense.py` |
| `src/losses/masked_object_mse.py` | `core/losses/masked_object_mse.py` |
| `src/models/dense_growth.py` | `architecture_growth/strategies/dense_growth.py` |
| `src/modules/spifil_dense_growth_module.py` | `methods/spifil_dense_growth_module.py` |
| `src/transforms/lab_augment.py` | `core/data/lab_augment.py` |
| `train.py` | `training/train.py` |
| `universal_model_ga/common.py` | `analysis/universal_model_ga/common.py` |
| `universal_model_ga/cross_dataset_evaluator.py` | `analysis/universal_model_ga/cross_dataset_evaluator.py` |
| `universal_model_ga/graph_clustering.py` | `analysis/universal_model_ga/graph_clustering.py` |
| `universal_model_ga/graph_extractor.py` | `analysis/universal_model_ga/graph_extractor.py` |
| `universal_model_ga/gspan_mining.py` | `analysis/universal_model_ga/gspan_mining.py` |
| `universal_model_ga/__init__.py` | `analysis/universal_model_ga/__init__.py` |
| `universal_model_ga/inventory.py` | `analysis/universal_model_ga/inventory.py` |

## Removed files

`src/` (data_modules, evaluate, losses, metrics, models, modules, transforms, utils, analysis) was split into `core/`, `evaluation/`, `methods/`, `architecture_growth/`; leftovers with no importer were dropped. Old root launchers (`run_experiments.py`, `retry_models_again.py`, `test.py`) and `scripts/*_ray.py` were replaced by `python -m infrastructure.ray.launch`. Other deletions were dead or one-off code.

- `analysis/distill/__init__.py`
- `analysis/distill/distill_destroys_flim.py`
- `analysis/distill/embedding_analysis.py`
- `analysis/distill/ruler_mismatch.py`
- `experiments/oneoff/run_missing_mlp.py`
- `retry_models_again.py`
- `run_experiments.py`
- `scripts/autoencoder_flim_ray.py`
- `scripts/classification_flim_ray.py`
- `scripts/distillation_conv_ray.py`
- `scripts/distillation_ray.py`
- `scripts/generate_mlp_configs.py`
- `scripts/normalize_reports.py`
- `scripts/run_ssl_ray.py`
- `scripts/test_dataset.py`
- `scripts/train_autoencoder_flim.py`
- `src/__init__.py`
- `src/analysis/Dockerfile.pyift`
- `src/analysis/__init__.py`
- `src/analysis/_docker_pyift_worker.py`
- `src/analysis/pyift_strategy.py`
- `src/analysis/spec.md`
- `src/analysis/tsne_flim.py`
- `src/data_modules/__init__.py`
- `src/data_modules/datasets/__init__.py`
- `src/data_modules/datasets/dataset.py`
- `src/data_modules/datasets/lejepa_dataset.py`
- `src/data_modules/datasets/multicrop_dataset.py`
- `src/data_modules/datasets/parasite_lejepa.py`
- `src/data_modules/lejepa.py`
- `src/data_modules/parasite.py`
- `src/data_modules/parasite_data_module_lejepa_splited.py`
- `src/data_modules/parasite_to_lejepa.py`
- `src/evaluate/README.md`
- `src/evaluate/__init__.py`
- `src/evaluate/__main__.py`
- `src/evaluate/classical_classifiers.py`
- `src/evaluate/constants.py`
- `src/evaluate/eval_growth_stages.py`
- `src/evaluate/eval_plotter.py`
- `src/evaluate/linear_probe.py`
- `src/evaluate/mlp.py`
- `src/evaluate/ray_mlp.py`
- `src/evaluate/ray_mlp_queue.py`
- `src/evaluate/svm.py`
- `src/evaluate/tsne_analysis.py`
- `src/evaluate/unified_eval.py`
- `src/evaluate/wandb_resolver.py`
- `src/losses/__init__.py`
- `src/losses/base.py`
- `src/losses/epps_pulley.py`
- `src/losses/lejepa_loss.py`
- `src/metrics/__init__.py`
- `src/metrics/classification.py`
- `src/metrics/linear_probe.py`
- `src/models/__init__.py`
- `src/models/autoencoder_resnet.py`
- `src/models/custom_cnn.py`
- `src/models/distillation.py`
- `src/models/encoders.py`
- `src/models/ijepa_encoder.py`
- `src/models/lejepa.py`
- `src/models/lejepa_flim.py`
- `src/models/models.py`
- `src/modules/__init__.py`
- `src/modules/autoencoder_flim_module.py`
- `src/modules/classification_flim_module.py`
- `src/modules/classifier_module.py`
- `src/modules/distillation_conv_module.py`
- `src/modules/distillation_module.py`
- `src/modules/distillation_onelayer_module.py`
- `src/modules/distillation_twolayer_module.py`
- `src/modules/lejepa_flim_module.py`
- `src/modules/lejepa_line_module.py`
- `src/modules/lejepa_module.py`
- `src/transforms/__init__.py`
- `src/transforms/multicrop.py`
- `src/transforms/object_crop.py`
- `src/utils/__init__.py`
- `src/utils/cli.py`
- `src/utils/constant.py`
- `src/utils/evaluate.py`
- `src/utils/get_names_wandb.py`
- `src/utils/wandb_cache.py`
- `test.py`

## Dependency map

- `core/`, `architectures/`, `methods/` are leaves imported by every operation.
- `training/` imports `core`, `methods`, `architectures`.
- `evaluation/` imports `core`, `architectures`, `methods`; it does not import `training/`.
- `architecture_search/` imports `core`, `architectures`, `evaluation` readouts (SVM); never `infrastructure.ray`.
- `architecture_growth/` imports `core`, `architectures`, `methods`, `evaluation`.
- `infrastructure/ray/launch.py` imports the runners lazily (inside functions): `training.runners.ray_train`, `evaluation.runners.ray_eval`, `architecture_growth.runners.{ray_growth,ray_spifil_dense}`.

## Ray integration

Train, eval, growth and spifil_dense run through `python -m infrastructure.ray.launch <yaml>` (key `runner:`). The GA does not use Ray: strategies are plain `python -m architecture_search.strategies.<...> --config <yaml>` processes; `architecture_search/queue.py` is a no-Ray multi-dataset queue. The launcher `runner: ga` delegates to `architecture_search.queue` (no Ray).

## GA strategy separation

One package per strategy under `architecture_search/strategies/`: `modehb`, `lemonade`, `pnas_cs`, `hmodehb`, `pymoo_ga`, `progressive_nas`, `abstract_init`. `scaling/` holds the scaling-law fits.

## Objectives, metrics, decision, selection

Extracted from `strategies/modehb/modehb.py` and `strategies/hmodehb/fitness_v2.py`; those modules (and `run_search.py`) re-import the names, so old call sites still work.

| Module | Contents |
|---|---|
| `objectives/kappa_flops.py` | MO-DEHB objectives (val kappa x FLOPs), `FLOPS_LO`, `FLOPS_HI`, `LAT_HI`, `FAIL_OBJ` |
| `objectives/hmodehb_fitness.py` | fitness_v2 objectives, `quality_of`, `finalize` |
| `metrics/profile.py` | `profile` (MACs, params; was in `run_search.py`) |
| `metrics/svm_fitness.py` | old `modehb/supervised_fitness.py` (deleted); uses only `core.svm.fit_svm` + `core.metrics` |
| `decision/pareto.py` | `dominates`, `nondominated_fronts`, `front_ranks`, `hypervolume`, `hv_contributions`, `crowding_distance`, `epsnet`, `REF_POINT` |
| `decision/constraints.py` | `widths_monotonic` (genome repair stays in `modehb`, it is genome specific) |
| `selection/promotion.py` | `select_promotions`, `mo_select` |

`pnas_cs._front` is kept in `pnas_cs` (different computation).

## Known limitations

- `test_eigh_many_cuda_bitwise_equal` segfaults (pre-existing, not caused by the refactor).
- Optional deps `lightgbm` and `hdbscan` are not installed; code paths using them fail on import.
- 95 eval YAML dry-runs fail on this host because their checkpoints are missing.
- `hmodehb` subclasses `LemonadeSearch` (arm B uses network morphisms).
- `spifil_growth_loop` patience is now 50 (accepted by the user).
- A full pytest comparison against the baseline was not run; only per-module checks (user request).

## Review follow-ups (05/12)

- Fixed: `evaluation/evaluators/growth_stages.py` root depth (3 levels), `progressive_nas/progressive.py` cache-identity root (`parents[3]`), `ga.yaml` `smoke_results_dir` -> `architecture_search/results_smoke`, stale `ga_search` paths in `research/`.
- Changed on purpose: MO-DEHB reports now live in `architecture_search/strategies/modehb/reports` (watchdog, monitor_report and `analysis/universal_model_ga` follow). The Jaci copy path in `monitor_report.py` assumes Jaci has the same layout.
- Known: `methods/autoencoder` AE probe falls back to `core.embedding.DEFAULT_EMBED_MODE`; rebinding `evaluation.readouts.svm.EMBED_MODE` no longer reaches it (no live caller does that).

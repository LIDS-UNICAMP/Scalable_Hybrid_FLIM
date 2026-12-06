# architecture_search

GA / NAS over SPiFiL encoders. No Ray: each strategy is a plain process.

| Strategy | Entry | Config |
|---|---|---|
| MO-DEHB v3/v4 | `python -m architecture_search.strategies.modehb.run_search --config <yaml>` | `experiments/architecture_search/search_spaces/modehb/` |
| LEMONADE | `python -m architecture_search.strategies.lemonade.run --config <yaml>` | `search_spaces/modehb/search_v3_lemonade*.yaml` |
| PNAS-CS | `python -m architecture_search.strategies.pnas_cs.run --config <yaml>` | `search_spaces/modehb/pnas_cs*.yaml` |
| H-MODEHB B0-B4 | `python -m architecture_search.strategies.hmodehb.run_hsearch --config <yaml>` | `search_spaces/hmodehb_b0b4/` |
| pymoo GA (old) | `architecture_search/strategies/pymoo_ga/` | `search_spaces/ga.yaml` |
| Progressive NAS | `architecture_search/strategies/progressive_nas/` | `search_spaces/progressive_*` |

- `queue.py`: multi-dataset queue (launcher `runner: ga`, YAMLs in `experiments/architecture_search/launch/`).
- `scaling/`: scaling-law fits and plots.
- `objectives/`, `metrics/`, `decision/`, `selection/`: objectives (kappa x FLOPs, fitness_v2), profiling and SVM fitness, Pareto and constraints, promotion; re-imported by the strategies.
- Rules: fitness = val kappa of the original SVM (`core.svm.fit_svm`) + FLOPs; test never selects; cap 5.5M params. Queue notes: `strategies/modehb/FILA_E_INSTRUCOES.md`.

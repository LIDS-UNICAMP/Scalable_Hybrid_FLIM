# experiments

YAML only, one folder per operation.

- `training/`: Ray train grids (`autoencoder`, `classification`, `distillation`, `lejepa`); `lightning/` = LightningCLI configs (old `configs/`).
- `evaluation/`: eval grids (`runner: eval`).
- `architecture_growth/`: growth grids (`runner: growth` / `spifil_dense`).
- `architecture_search/launch/`: launcher YAMLs (`runner: ga`); `search_spaces/`: GA strategy configs (old `ga_search/config`).

Ray YAMLs: `python -m infrastructure.ray.launch <yaml> --dry-run`. GA configs: `python -m architecture_search.strategies.<strategy>.run... --config <yaml>`.

# infrastructure/ray

Ray launcher for train, eval, growth and spifil_dense (the GA does not use Ray).

```
python -m infrastructure.ray.launch <experiment.yaml> [--dry-run]
```

- `launch.py`: entry; maps `runner:` to `training.runners.ray_train`, `evaluation.runners.ray_eval`, `architecture_growth.runners.{ray_growth,ray_spifil_dense}`; `ga` goes to `architecture_search.queue` (no Ray). Runners are imported lazily.
- `schema.py`: experiment YAML schema. `grid.py`: grid expansion. `paths.py`: output paths.
- `preflight.py`: mandatory check before `ray.init()` (also on `--dry-run`).
- `scheduler.py`, `skip.py`, `execution_state.py`: GPU scheduling, skip of finished points, run state.

# ga_search — o que dá para rodar aqui e como rodar

> Escrito em 20/11/2026 (branch `genetic_algorithm`). Todos os smokes abaixo foram rodados **de verdade, só em CPU**,
> com saída em `/dados/home/moliveira/artifacts/_smoke_doc_ga/<tipo>`.

## O que dá para rodar aqui

| Tipo / ferramenta | Entrada | O que faz |
|---|---|---|
| MO-DEHB v3 (busca híbrida) | `modehb/run_search.py` + `config/modehb/search_v3.yaml` | GA+Hyperband multiobjetivo (κ val × FLOPs), população SPiFiL, leitura cov_head + scaler |
| MO-DEHB v3 com semente | `search_v3_seeded.yaml` | igual ao v3, com sementes externas (SPiFiL pequeno) |
| LEMONADE | `search_v3_lemonade.yaml` | evolução por morfismos de rede (filhos herdam pesos do pai) |
| LEMONADE com semente | `search_v3_lemonade_seeded.yaml` | LEMONADE partindo do SPiFiL pequeno (variantes > 5,5M são puladas) |
| GA v4 | `search_v4.yaml` | MO-DEHB com faixas B0–B4 até 5,5M, leitura so2_4096 **sem scaler**, OOM sem punição |
| PNAS-CS | `pnas_cs.yaml` | Progressive NAS com compound scaling a partir do SPiFiL pequeno (régua v3) |
| PNAS-CS v4 | `pnas_cs_v4.yaml` | PNAS-CS com a régua do GA v4 (so2_4096 sem scaler) |
| H-MODEHB (braços A…) | `hmodehb/run_hsearch.py --arm A` + `config/hmodehb_b0b4/base.yaml` | busca hierárquica B0–B4 (fitness v2 ORIG) |
| Cadeia de crescimento B0→B4 | `hmodehb/growth_chain.py` + `config/hmodehb_b0b4/growth*.yaml` | cresce a rede faixa a faixa por morfismos sem estragar o SPiFiL |
| GA antigo (pymoo) | `run_ga.py` + `config/ga.yaml` | Etapa 1 antiga: MixedVariableGA por dataset × split × pct |
| Crescimento pelo launcher Ray | `python -m experiments.ray.launch experiments/autoencoder/growth_*.yaml` | crescimento ANTIGO (`flim.spifil.grow` + autoencoder FLIM); **não** é a cadeia B0→B4 |
| Rede universal | `universal_model_ga/cross_dataset_evaluator.py` | não é GA: reconstrói cada arquitetura achada pelo GA em cada base e mede quem generaliza |
| Leis de escala / plots | `run_scaling.py`, `analyze_laws.py`, `plot_laws.py` | ajustes e gráficos sobre resultados já existentes |
| Testar o melhor | `research/spifil_b0b4/readout_x/{select_ga_best,run_ga_best,eval_backbone_head,run_all_untested}.py` | teste com SVM original + TTA8, depois da busca |

## A régua (vale para todos)

- **Fitness = κ de VALIDAÇÃO da SVM original** (`core.svm.fit_svm`: linear, C=100, ovo, `max_iter=-1`) **+ FLOPs**.
  O **teste nunca seleciona**; só é medido depois.
- **Leitura:** régua antiga (v3, LEMONADE, PNAS-CS, H-MODEHB) = `cov_head` + StandardScaler (no log aparece
  `scaler=standard`). Régua v4 (GA v4, PNAS-CS v4) = `so2_4096` **sem scaler** (`scaler=none`). Confirmado nos logs dos smokes.
- **Teto 5,5M parâmetros:** `param_cap: 5500000` (v4) / `hard_cap: 5500000` (growth). Acima disso = infeasible, antes do treino.

## Pré-requisitos (todos os tipos)

```bash
conda activate scalable_FLIM          # ative o env e rode tudo da raiz do repo
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib   # só para comandos fora do launcher (o launcher já põe isso no GA)
```

- Dados: `/dados/home/moliveira/datasets/organized/<ds>` (flowers, remote_sensing, ham10000, aid, coconut_trees).
- `artifacts/` do repo é symlink para `/dados/home/moliveira/artifacts` (rsync precisa de `-k`).
- Pesos FLIM: só o crescimento antigo do launcher (`init: flim`). Os PNAS-CS / *_seeded leem o SPiFiL pequeno
  (`artifacts/external_ssl_pequeno/...`), que já existe.
- Bases permitidas: só as 5 naturais acima. **Nenhum parasita** (nem pre, nem raw).

## Como rodar: um YAML, um comando

Todo GA (smoke ou real) entra **só por um YAML** em `experiments/ga/`, pelo launcher. Sem `--set`, sem env,
sem flag na linha de comando:

```bash
python -m experiments.ray.launch experiments/ga/<tipo>_smoke.yaml   # smoke em CPU, 15 min
python -m experiments.ray.launch experiments/ga/<tipo>.yaml         # real, GPU 2
```

`<tipo>` ∈ `modehb_v3`, `modehb_v3_seeded`, `lemonade`, `lemonade_seeded`, `ga_v4`, `pnas_cs`, `pnas_cs_v4`,
`hmodehb_A`, `growth_chain_v3`. Para ver o que vai rodar (YAML final, env e comando) sem rodar nada,
acrescente `--dry-run`. O `LD_LIBRARY_PATH` sai do YAML para o processo do GA; o launcher em si não precisa dele.

Execução real numa sessão tmux que fecha sozinha (o log de cada job já vai para `logs/<name>_<dataset>.log`):

```bash
tmux new -d -s ga_v4 'conda activate scalable_FLIM && python -m experiments.ray.launch experiments/ga/ga_v4.yaml'
```

### YAMLs prontos para rodar

Todos em `experiments/ga/`; rode da raiz do repo com o env `scalable_FLIM` ativado (`conda activate scalable_FLIM`). `_base/*.yaml` não roda sozinho (só se herda).

| arquivo | o que roda (tipo, base) | onde | herda de | comando |
|---|---|---|---|---|
| `modehb_v3.yaml` | MO-DEHB v3, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/modehb_v3.yaml` |
| `modehb_v3_seeded.yaml` | MO-DEHB v3 com semente, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/modehb_v3_seeded.yaml` |
| `lemonade.yaml` | LEMONADE, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/lemonade.yaml` |
| `lemonade_seeded.yaml` | LEMONADE com semente, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/lemonade_seeded.yaml` |
| `ga_v4.yaml` | GA v4, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/ga_v4.yaml` |
| `ga_v4_smoke.yaml` | GA v4, remote_sensing | CPU smoke (15 min) — teste rápido em CPU que só confere se a busca roda de ponta a ponta sem quebrar (não é resultado); todo `<tipo>.yaml` tem um `<tipo>_smoke.yaml` igual | `ga_v4.yaml`, `_base/smoke_cpu.yaml` | `python -m experiments.ray.launch experiments/ga/ga_v4_smoke.yaml` |
| `pnas_cs.yaml` | PNAS-CS, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/pnas_cs.yaml` |
| `pnas_cs_v4.yaml` | PNAS-CS v4, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/pnas_cs_v4.yaml` |
| `hmodehb_A.yaml` | H-MODEHB braço A, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/hmodehb_A.yaml` |
| `growth_chain_v3.yaml` | Cadeia B0→B4 v3, remote_sensing | GPU 2 | `_base/athena.yaml`, `_base/gpu2.yaml` | `python -m experiments.ray.launch experiments/ga/growth_chain_v3.yaml` |
| `ga_v4_flowers.yaml` | GA v4, flowers | GPU 2 | `ga_v4.yaml` (só troca o dataset) | `python -m experiments.ray.launch experiments/ga/ga_v4_flowers.yaml` |
| `ga_v4_aid.yaml` | GA v4, aid | GPU 2 | `ga_v4.yaml` (só troca o dataset) | `python -m experiments.ray.launch experiments/ga/ga_v4_aid.yaml` |

### Herança (`yaml_s:`)

Um YAML pode herdar de outros: `yaml_s: [a.yaml, b.yaml]` (caminho relativo ao próprio arquivo). Os pais entram
na ordem da lista e o filho vence; o merge é profundo (mapeamento desce, lista e valor são trocados inteiros);
a herança é recursiva e ciclo dá erro. Vale para qualquer YAML do launcher (`experiments/ray/schema.py:read`).

```
_base/athena.yaml   python e env do filho (LD_LIBRARY_PATH, CUDA_DEVICE_ORDER, PYTORCH_CUDA_ALLOC_CONF),
                    threads, wandb, GPUs permitidas [2, 3]
_base/gpu2.yaml     device cuda, gpu_ids [2], sem timeout
_base/smoke_cpu.yaml device cpu, timeout 900, threads 12, overrides do smoke, wandb off,
                    work_dir /dados/home/moliveira/artifacts/_smoke_doc_ga/{name}/{dataset}

<tipo>.yaml        herda [_base/athena.yaml, _base/gpu2.yaml]  + entry, config, datasets, seed, work_dir
<tipo>_smoke.yaml  herda [<tipo>.yaml, _base/smoke_cpu.yaml]   + name (e gset na cadeia)
```

Exemplo completo (`ga_v4.yaml`; o `ga_v4_smoke.yaml` é só `yaml_s: [ga_v4.yaml, _base/smoke_cpu.yaml]` + `name`):

```yaml
yaml_s: [_base/athena.yaml, _base/gpu2.yaml]
name: ga_v4
runner_args:
  entry: ga_search.modehb.run_search
  config: ga_search/config/modehb/search_v4.yaml
  datasets: [remote_sensing]
  seed: 42
output:
  work_dir: artifacts/modehb_v4/{dataset}/state/seed42   # = o default do GA (retoma o que já existe)
```

### Chaves do YAML (runner `ga`)

| chave | vira | observação |
|---|---|---|
| `runner_args.entry` | `python -m <entry>` | `ga_search.modehb.run_search`, `ga_search.hmodehb.run_hsearch` ou `ga_search.hmodehb.growth_chain` |
| `runner_args.config` | `--config` (`--growth-config` na cadeia) | config-base do GA, relativo ao repo |
| `runner_args.arm` | `--arm` | obrigatório no `run_hsearch`, proibido nos outros |
| `runner_args.datasets` | `--dataset`, um job por dataset | repartidos pelas `gpu_ids`; cada GPU roda os seus em fila |
| `runner_args.seed` | `--seed` | |
| `runner_args.device` | `--set device=` (`--device` na cadeia) | `cpu` esvazia `CUDA_VISIBLE_DEVICES`; `cuda` usa a GPU do job |
| `runner_args.timeout` | `timeout <s>` na frente do comando | `null` = sem limite; estourou → status `timeout` |
| `runner_args.gset` | `--gset k=v` | só na cadeia (config de crescimento) |
| `runner_args.env` | env do processo do GA | `LD_LIBRARY_PATH` etc. |
| `runner_args.python` | o interpretador do GA | default: o mesmo do launcher |
| `runner_args.allowed_gpus` | — | só estreita: qualquer GPU fora de {2, 3} é recusada pelo schema |
| `resources.gpu_ids` | `CUDA_VISIBLE_DEVICES` (+ `CUDA_DEVICE_ORDER=PCI_BUS_ID`) | só 2 e 3 |
| `resources.cpus_per_experiment` | `MODEHB_THREADS`, `OMP/MKL/OPENBLAS_NUM_THREADS` | o GA reescreve OMP a partir de `MODEHB_THREADS` |
| `overrides` | `--set chave=valor` | chaves do config **já traduzido** (`search.*`, `train.*`, `data.*`); valor em YAML |
| `output.work_dir` | `--set output_dir=` (`--out` na cadeia) | aceita `{dataset}` e `{name}` |
| `output.log_dir` | `<log_dir>/<name>_<dataset>.log` | stdout+stderr de cada job (append) |
| `wandb.enabled` / `wandb.project` | `--set wandb.enabled=` / `wandb.project=` | a cadeia força `wandb.enabled=false` |

Outros (fora do launcher, inalterados):

```bash
# GA antigo (só estima o custo; o --smoke dele usa helminth_larvae e grava em ga_search/results_smoke)
CUDA_VISIBLE_DEVICES= python -m ga_search.run_ga --smoke --estimate
# Crescimento antigo pelo launcher (só o plano). Real: GPUs via resources.gpu_ids do YAML ([2,3]) e RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
python -m experiments.ray.launch experiments/autoencoder/growth_grid4.yaml --dry-run --set skip=state
# Rede universal (depois que os GAs terminarem); só --help foi testado
python -m universal_model_ga.cross_dataset_evaluator --stage build --workers 4 --threads 8
CUDA_DEVICE_ORDER=PCI_BUS_ID python -m universal_model_ga.cross_dataset_evaluator --stage eval --device cuda:2 --shard 0/2
python -m universal_model_ga.cross_dataset_evaluator --stage report
```

## Saídas, retomada e teste do melhor

- **Onde fica:** `paths.state_dir` do YAML + `seed<N>`, ex. `artifacts/modehb_v4/<ds>/state/seed42/` com
  `search_state.json` (tudo que já foi avaliado) e `candidates/` (um diretório por candidato: encoder, métricas).
  Pareto/logs/checkpoints em `artifacts/modehb_v4/<ds>/{pareto,logs,checkpoints}`. Cadeia B0→B4: tudo dentro do `--out`.
- **Retomar:** é o **mesmo comando** (`python -m experiments.ray.launch experiments/ga/<tipo>.yaml`): os três GAs
  fazem o replay sozinhos quando já existe `search_state.json` no `work_dir`.
  O replay compara o config: se mudou algo que altera a busca → `ConfigDrift` e para. Na cadeia B0→B4 o drift é
  aceito por chave com `--allow-drift <chave>` (ainda não exposto no YAML).
- **Testar o melhor** (sempre depois, nunca na seleção): `research/spifil_b0b4/readout_x/select_ga_best.py` →
  `run_ga_best.py` (roda `eval_backbone_head.py` com SVM original + `--tta8`, cabeças gap1280 + so2_4096_pca + TTA8);
  `run_all_untested.py` varre todos os modelos sem teste (ga/pnas/growth) e escolhe GPU pela memória real.

## Armadilhas conhecidas

- **`memory_budget_gb` muda o replay:** a fila sobrescreve conforme a GPU; retomar com outro valor muda o plano → ConfigDrift / pontos refeitos. Retome com o mesmo valor.
- **OOM de contenção:** dois processos na mesma GPU estouram; v4 trata OOM sem punir o candidato (retry), mas não lance dois GAs na mesma GPU sem teto (`gpu_process_cap_gb`).
- **Só GPUs 2 e 3** do athena, para treino e teste; 0/1 nunca.
- **Threads:** o GA reescreve `OMP_NUM_THREADS` a partir de `MODEHB_THREADS` (default nº de CPUs // 12); o runner `ga` exporta os dois.
- **Launcher Ray (growth antigo):** precisa `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0`; matar o processo perde o `skip:state` (refaz pontos — confira "pulado(s)").
- **Não mexer no git da pasta principal com runner vivo** (checkout/troca de branch troca o código no meio da busca). Use um worktree/clone para experimentar.
- `LD_LIBRARY_PATH` esquecido derruba tudo no import do PIL.
- `run_ga.py` tem que rodar como módulo (`-m ga_search.run_ga`); como script dá `ModuleNotFoundError: ga_search`.
- O `--smoke` do GA antigo usa `helminth_larvae` (parasita): serve só para ver se o código ainda importa e estima.
- `pgrep` pode devolver o PID do servidor tmux: confira com `ps -o cmd` antes de matar.

## Resumo dos smokes (CPU, remote_sensing, 20/11/2026)

Os 10 smokes rodaram **ao mesmo tempo** na CPU (OMP 12 cada), com timeout de 15 min. Todos chegaram à fitness
de verdade (SVM C=100 no κ de val) e gravaram `search_state.json` + `candidates/`, mas nenhum fechou o bracket
no tempo. Com `output_dir` sobrescrito o estado fica direto em `<output_dir>/` (sem `seed42/`). Hoje cada um é
`python -m experiments.ray.launch experiments/ga/<tipo>_smoke.yaml` (saída em `_smoke_doc_ga/<tipo>_smoke/<ds>`).

| tipo | config | comando smoke | status | tempo |
|---|---|---|---|---|
| MO-DEHB v3 | `search_v3.yaml` | `<tipo>_smoke.yaml` | não terminou (3 candidatos, 9 fits SVM; scaler=standard) | >15 min |
| MO-DEHB v3 semente | `search_v3_seeded.yaml` | `<tipo>_smoke.yaml` | não terminou (4 cand., 18 fits) | >15 min |
| LEMONADE | `search_v3_lemonade.yaml` | `<tipo>_smoke.yaml` | não terminou (2 cand., 5 fits) | >15 min |
| LEMONADE semente | `search_v3_lemonade_seeded.yaml` | `<tipo>_smoke.yaml` | não terminou (4 cand., 14 fits; variantes >5,5M puladas) | >15 min |
| GA v4 | `search_v4.yaml` | `<tipo>_smoke.yaml` | não terminou (3 cand., 9 fits; scaler=none) | >15 min |
| PNAS-CS | `pnas_cs.yaml` | `<tipo>_smoke.yaml` | não terminou (3 cand., 9 fits) | >15 min |
| PNAS-CS v4 | `pnas_cs_v4.yaml` | `<tipo>_smoke.yaml` | não terminou (2 cand., 8 fits) | >15 min |
| H-MODEHB A | `hmodehb_b0b4/base.yaml` | `hmodehb_A_smoke.yaml` | não terminou (3 cand., 9 fits) | >15 min |
| Cadeia B0→B4 | `hmodehb_b0b4/growth_v3.yaml` | `growth_chain_v3_smoke.yaml` | não terminou (seeds B0 pontuadas, 7 fits; sem filho aceito ainda) | >15 min |
| GA antigo | `config/ga.yaml` | `run_ga --smoke --estimate` | ok (estimativa: 2,4 h na Etapa 1) | 6 min |
| Crescimento launcher | `experiments/autoencoder/growth_grid4.yaml` | `launch --dry-run` | ok (18 pontos, 144 comandos, nada executado) | 15 s |
| Rede universal | — | `cross_dataset_evaluator --help` | ok só import/CLI | 0 s |

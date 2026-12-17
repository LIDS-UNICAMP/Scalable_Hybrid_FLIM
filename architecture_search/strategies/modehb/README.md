# GA (MO-DEHB progressivo) — como rodar

Ponto de entrada único: `architecture_search/strategies/modehb/run_search.py`. O YAML é a única entrada; `--dataset`, `--seed` e `--set chave=valor` sobrescrevem.

## Configs

| Config | Gera | O que é |
|---|---|---|
| `experiments/architecture_search/search_spaces/modehb/search_v3.yaml` | `artifacts/modehb_hybrid/` | busca híbrida (SPiFiL + AE local + SSL), a principal |
| `experiments/architecture_search/search_spaces/modehb/search_v3_lemonade.yaml` | `artifacts/modehb_lemonade/` | mesma busca com mutações estilo LEMONADE |
| `experiments/architecture_search/search_spaces/modehb/search_v3_lemonade_seeded.yaml` | `artifacts/modehb_lemonade_seeded/` | LEMONADE semeado com os melhores anteriores |
| `experiments/architecture_search/search_spaces/modehb/search_v3_seeded.yaml` | — | híbrida semeada |
| `experiments/architecture_search/search_spaces/modehb/search_v4.yaml` | `artifacts/modehb_v4/` | v4 (PNAS + teto de 5,5M antes do treino) |
| `experiments/architecture_search/search_spaces/modehb/pnas_cs*.yaml` | — | espaço de células estilo PNAS |
| `experiments/architecture_search/search_spaces/modehb/search.yaml` | `artifacts/modehb/` | esquema original (I11) |
| `experiments/architecture_search/search_spaces/modehb/datasets/<base>.yaml` | — | caminhos, split e contagens de cada base (o split da busca do ham10000 é `split1_modehb.json`) |
| `experiments/architecture_search/search_spaces/modehb/ablations/*.yaml` | — | ablações (ativação, BN, init, AE local, pooling, SSL, TTA, whitening...) |

## Rodar uma busca

```bash
conda activate scalable_FLIM
cd /dados/home/moliveira/Scalable_Hybrid_FLIM
python -m ga_search.modehb.run_search \
  --config experiments/architecture_search/search_spaces/modehb/search_v3.yaml \
  --dataset aid --seed 42 \
  --set output_dir=artifacts/modehb_hybrid/aid/state/seed42 \
  --set search.stratified.memory_budget_gb=20 \
  --set gpu_process_cap_gb=24
```

- Retomar: o mesmo comando com `--resume` (relê `search_state.json` e continua; nunca recomeça do zero).
- Bases: flowers, remote_sensing, ham10000, aid, coconut_trees (parasitas só para testes).
- GPU: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id>`; só Jaci e athena GPU 2/3. Rodar em tmux, sem `.sh`:
  `tmux new-session -d -s ga_aid "bash -c 'python -m ga_search.modehb.run_search ... >> artifacts/modehb_hybrid/aid/logs/search_s42.log 2>&1'"`
- Fitness: κ de validação da SVM original (`core.svm.fit_svm`, C=100) + FLOPs. O teste nunca entra na busca.

## Saídas (por busca)

`<output_dir>/search_state.json` (jobs, genomas, Pareto), `config_resolved.yaml` (config efetiva) e
`candidates/<cand>/f<fidelidade>/{encoder.pt,result.json}` (fidelidade F = épocas: AE local + SSL).

## Depois da busca

- Teste (SVM original + TTA8, só leitura): `research/spifil_b0b4/readout_x/eval_backbone_head.py` e `run_all_untested.py`.
- Tempo gasto por busca: `A_reports/2026-11/20/tempo_execucao_GA_20261120.md`.
- Regras e fila: `architecture_search/strategies/modehb/FILA_E_INSTRUCOES.md`.

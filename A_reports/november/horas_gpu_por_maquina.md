# Horas de GPU por máquina e GPU (até 20/11/2026)

**Resumo:** ~1.116 horas-job no athena e ~881 na Jaci. Como muitos jobs dividem a mesma GPU ao mesmo tempo, o tempo de GPU *realmente ocupada* é bem menor: athena GPU 2 ≈ 76 h, GPU 3 ≈ 84 h, Jaci GPU 0 ≈ 93 h (sem contar os testes).

## Como cada número foi medido

- **horas-job** = soma das durações de cada job (se 4 jobs rodam juntos por 1 h na mesma GPU, contam 4 h). Não há multiplicação por fração de GPU.
- **horas-GPU-ocupada** = união dos intervalos por GPU (os mesmos 4 jobs contam 1 h). Só existe onde há início e fim.
- Buscas GA / LEMONADE / PNAS-CS: campo `gpu_hours` de cada job no `search_state.json` (wall-clock do job na GPU) — **medido**. Início = `time` − `gpu_hours`.
- Cadeias B0–B4: `wall_s` do `result.json` de cada nó (inclui AE/SSL/readout) — **medido**; início/fim vêm do mtime (estimado).
- Testes readout_x: duração da linha `[END]` do `all_untested_runner.log` — **medido**, mas inclui a parte SVM em CPU (é teto).
- Híbridos de outubro, A2, B-attn: do log/lock até o mtime — **estimado/misto** (ver coluna).
- Benchmark FMs: segundos das linhas `[bench]` — medido, sem horário (sem união).
- "outros": logs de `/exps/moliveira/queues/logs` (sol.*, spf*, SSL pequeno...) da primeira à última timestamp — **estimado**, pode inflar se o log juntou vários runs. SVM e `law*` foram excluídos (CPU).
- Athena em UTC; Jaci em −03 (como enviado pela sessão claude_GA_JACI).

## Sem dupla contagem

- Os `search_state.json` do athena são **cópias** dos da Jaci (gpu_hours idênticos). No athena contei só buscas que **não existem na Jaci** (C01_2350, C01_final flowers/larvae, cudafail, fullepoch, gpu2_parado, lemonade_C01_2350, pnas_cs*) e os jobs de `modehb_hybrid/flowers` posteriores à cópia de 19/11. O resto fica na Jaci.
- Cadeias `growth_v3_jaci` contadas só na Jaci.
- Linhas da fila (`gpu3_queue.json`/`gpu_launcher.log`) que repetem busca, cadeia, teste, A2, B-attn ou híbrido foram descartadas — vale a fonte específica.
- **GPU "2/3"**: PNAS-CS remote_sensing e cadeias v3 não gravam a GPU. **GPU "?"**: logs antigos (06–13/11) sem CUDA_VISIBLE_DEVICES.

## (1) Resumo por máquina × GPU

| máquina | GPU | horas-job | horas-GPU-ocupada (união) | jobs | período | medido/est. |
|---|---|---|---|---|---|---|
| athena | 0 | 3,7 | 0,6 | 29 | 18/11 22:52 → 23:29 UTC | medido (só testes ≤1 h) |
| athena | 1 | 1,7 | 0,6 | 16 | 18/11 22:52 → 23:31 UTC | medido (só testes ≤1 h) |
| athena | 2 | 329,2 | 75,9 | 490 | 15/11 12:46 → 20/11 15:15 UTC | medido (híbridos out. misto) |
| athena | 3 | 500,1 | 83,6 | 540 | 17/11 02:08 → 20/11 15:14 UTC | medido (B-attn/A2 estimado) |
| athena | 2 ou 3 (não gravado) | 109,6 | 59,6* | 305 | 16/11 14:26 → 19/11 02:35 UTC | medido |
| athena | ? (logs antigos) | 171,3 | 34,6* | 86 | 06/11 19:33 → 13/11 04:55 UTC | estimado |
| **athena total** | | **1.115,5** | | 1.466 | 06/11 → 20/11 | |
| Jaci | 0 | 881,2 (GA 620 + testes 255,7 + cadeias 5,5) | ~92,5 (GA 87 + cadeias 5,5; testes n/d) | 3.385 + 3.180 + 28 | 14/11 00:21 → 18/11 22:xx (−03) | GA medido; testes estimado (teto) |
| **total geral** | | **~1.997** | | | | |

\* união só dentro do grupo; pode sobrepor com GPU 2/3.

## (2) Por GPU × família

### Jaci GPU 0 (fonte: sessão claude_GA_JACI, gpu_hours do run_search)

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (−03) | medido/est. |
|---|---|---|---|---|---|---|
| GA híbrido search_v3 | 346,3 | 57,6 | 1300 | 11 bases | 16/11 09:25 → 18/11 19:14 | medido |
| LEMONADE | 182,5 | 52,7 | 901 | aid, coconut, eggs, flowers, ham, larvae, RS | 16/11 02:30 → 18/11 17:13 | medido |
| GA híbrido C01 final | 21,3 | 10,5 | 146 | RS | 15/11 10:47 → 21:21 | medido |
| LEMONADE C01 final | 20,5 | 15,1 | 185 | RS | 15/11 05:51 → 21:09 | medido |
| LEMONADE semeado | 10,4 | 10,3 | 139 | RS | 17/11 23:56 → 18/11 14:54 | medido |
| GA só SPiFiL | 9,2 | 9,2 | 476 | flowers, RS | 14/11 01:16 → 13:34 | medido |
| GA v4 | 4,9 | 4,9 | 20 | RS | 18/11 14:21 → 19:17 | medido |
| versões antigas do GA | 25,4 | 12,5 | 218 | aid, coconut, ham, protozoan, RS | 14/11 00:21 → 15/11 18:49 | medido |
| **total GA** | **620** | **87** | 3385 | | 14/11 → 18/11 | medido |
| testes readout_x (SVM+TTA) | 255,7 | n/d | 3180 | 10 bases | — | estimado (inclui SVM em CPU; teto) |
| cadeias v3_jaci | ~5,5 | ~5,5 | 28 nós | aid, ham, coconut, flowers | 18/11 | estimado (mtime) |
| híbridos de outubro, curvas %, SPiFiL denso | não medido | | | | | sem registro |




### athena GPU 0

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| testes 100%/TTA8 | 3,7 | 0,6 | 29 | aid, flowers, ham10000, remote_sensing | 18/11 22:52 → 18/11 23:29 | medido | all_untested_runner.log |

### athena GPU 1

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| testes 100%/TTA8 | 1,7 | 0,6 | 16 | aid, coconut_trees, flowers, ham10000, remote_sensing | 18/11 22:52 → 18/11 23:31 | medido | all_untested_runner.log |

### athena GPU 2

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| testes por % | 205,0 | 24,4 | 180 | aid, flowers, ham10000, remote_sensing | 19/11 13:58 → 20/11 15:13 | medido | all_untested_runner.log |
| GA modehb híbrida | 41,6 | 13,3 | 194 | coconut_trees, eggs, eggs_raw, flowers, larvae, larvae_raw, protozoan_raw | 15/11 12:46 → 18/11 22:30 | medido | search_state.json |
| híbridos de outubro | 33,0 | 18,1 | 7 | coconut_trees, flowers, ham10000, remote_sensing | 18/11 03:09 → 18/11 23:59 | misto | oct_hybrid_coconut_trees_seed42.train.lo, oct_hybrid_flowers_seed43.eval.log, oc |
| crescimento B0–B4 v2 | 28,7 | 28,6 | 7 | flowers, remote_sensing | 17/11 15:09 → 19/11 18:21 | medido | result.json |
| testes 100%/TTA8 | 14,9 | 11,1 | 80 | aid, coconut_trees, flowers, ham10000, remote_sensing, várias/? | 18/11 22:52 → 20/11 15:15 | medido | all_untested_runner.log |
| LEMONADE | 5,6 | 2,2 | 8 | coconut_trees, eggs, flowers, larvae | 15/11 21:32 → 15/11 23:47 | medido | search_state.json |
| PNAS-CS | 0,4 | 0,4 | 14 | ham10000 | 18/11 18:42 → 18/11 19:06 | medido | search_state.json |

### athena GPU 2/3

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| PNAS-CS | 57,7 | 51,5 | 168 | remote_sensing | 16/11 14:26 → 18/11 18:50 | medido | search_state.json |
| crescimento B0–B4 v3 | 48,7 | 22,9 | 122 | aid, flowers, remote_sensing | 18/11 03:00 → 19/11 02:35 | medido | result.json |
| crescimento B0–B4 v3 smoke | 3,1 | 2,2 | 15 | aid, flowers, remote_sensing | 18/11 02:46 → 19/11 01:51 | medido | result.json |

### athena GPU 3

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| testes por % | 172,4 | 26,2 | 194 | aid, coconut_trees, flowers, ham10000, remote_sensing | 19/11 12:12 → 20/11 15:14 | medido | all_untested_runner.log |
| crescimento B0–B4 v2 | 142,8 | 41,2 | 123 | aid, coconut_trees, flowers, ham10000, remote_sensing | 17/11 17:21 → 19/11 10:45 | medido | result.json |
| testes 100%/TTA8 | 59,6 | 21,5 | 156 | aid, coconut_trees, flowers, ham10000, larvae, larvae_raw, protozoan, protozoan_raw, remote_sensing, várias/? | 18/11 22:52 → 20/11 15:08 | medido | all_untested_runner.log |
| B-attn | 52,5 | 32,4 | 11 | aid, coconut_trees, eggs, eggs_raw, flowers, ham10000, larvae, larvae_raw, protozoan, protozoan_raw, remote_sensing | 17/11 03:28 → 18/11 11:50 | estimado | B-attn-E0E8-aid, B-attn-E0E8-coconut_trees, B-attn-E0E8-eggs, B-attn-E0E8-eggs_r |
| PNAS-CS | 23,7 | 12,3 | 18 | flowers, ham10000 | 17/11 02:08 → 17/11 14:25 | medido | search_state.json |
| híbridos de outubro | 22,0 | 22,0 | 3 | aid, flowers | 18/11 06:53 → 19/11 05:07 | misto | oct_hybrid_aid_seed42.train.log, oct_hybrid_flowers_seed42.eval.log, oct_hybrid_ |
| A2 | 14,5 | 14,5 | 3 | flowers, remote_sensing | 17/11 03:28 → 17/11 17:57 | misto | job0.log, job3.log, job4.log |
| benchmark FMs (extração) | 7,4 | 0,0 | 6 | coconut_trees, ham10000 | — → — | medido | sol.benchmark_coco_ham100.log |
| outros (sol.*/spf*/SSL pequeno, logs) | 3,4 | 3,4 | 2 | várias | 17/11 20:40 → 18/11 00:05 | medido | gpu3_queue.json |
| testes FMs (readout_x) | 1,7 | 1,2 | 24 | aid, coconut_trees, flowers, ham10000, remote_sensing | 19/11 11:41 → 19/11 12:57 | medido | all_untested_runner.log |

### athena GPU ?

| família | horas-job | horas-GPU-ocupada | jobs | bases | período (UTC) | medido/est. | fonte |
|---|---|---|---|---|---|---|---|
| outros (sol.*/spf*/SSL pequeno, logs) | 154,5 | 34,6 | 27 | parasita, remote_sensing, várias | 06/11 19:33 → 13/11 04:55 | medido | amostra.imb.log, bg1_gem50.log, g1x1024_ae_rs.log, l1fast.log, l1fast_k.log, l1f |
| benchmark FMs (extração) | 14,1 | 0,0 | 58 | aid, coconut_trees, eggs, flowers, ham10000, larvae, protozoan, remote_sensing | — → — | medido | bench.log, sol.benchmark_coco_ham.log, sol.benchmark_resnet50.log |
| rede universal (ucross) | 2,6 | 0,0 | 1 | várias | 20/11 15:30 → — | medido | ucross_build.log |

## (3) Por base (horas-job)

Athena calculado aqui; Jaci só tem quebra por base onde a sessão Jaci deu base única.

| base | athena | Jaci (atribuível) |
|---|---|---|
| ham10000 | 292,1 | parte dos 346 + 183 (sem quebra) |
| flowers | 223,1 | parte |
| remote_sensing | 196,7 | ≥ 61,3 (C01 final GA/LEMONADE, semeado, GA v4) |
| aid | 115,7 | parte |
| coconut_trees | 69,2 | parte |
| várias (logs sem base, ucross) | 157,6 | testes 255,7 (10 bases) |
| **parasitas** (protozoan 19,6, larvae 16,7, eggs 10,1, protozoan_raw 8,0, eggs_raw 2,2, larvae_raw 2,0, outros 2,6) | 61,2 | parte |

Para fechar a coluna Jaci por base é preciso pedir à claude_GA_JACI o `gpu_hours` por busca/base.

## Ressalvas

- Testes (readout_x): horas-job 205 h na GPU 2 viram só 24 h de GPU ocupada — muitos testes em paralelo, e parte do tempo é SVM na CPU.
- A fila também registra A2 na GPU 2 (27 h) que o levantamento do `exps/a2` não confirma; fiquei com o `exps/a2` (só GPU 3).
- 75 nós de cadeia sem `wall_s` e 169 logs sem timestamp ficaram de fora → athena é **limite inferior**.
- Rede universal (ucross) ainda rodando em 20/11 (2,6 h até agora).
- CSVs brutos: scratchpad da sessão (`gpuh/*.csv`), não versionados.

## Planejado e não rodou

**Resumo:** cerca de 210 jobs de treino do athena e cerca de 2.200 testes ficaram parados, quase todos pela ordem do usuário de 18/11 19:30 ("GPUs 2/3 só para TESTES"). Se tudo rodasse, seriam aproximadamente **2.000 h-job de treino e 1.700 h-job de teste** (**estimativa**).

Como estimei: multipliquei pela duração já medida de um job do mesmo tipo.
- Cadeia v3: cerca de 18 h (superpixels_prune levou 17,1 e 19,1 h).
- Cadeia v2 fix5: cerca de 25 h.
- GA v4: cerca de 5 h (na Jaci levou 4,9 h).
- Híbrido de outubro: cerca de 9 h por seed.
- A2: cerca de 4,8 h por job.
- Teste por %: média de 1,0 h. Teste 100%: média de 0,28 h. Nos dois casos é um teto, porque a medida inclui o SVM, que roda na CPU.

Quando um job foi pausado no meio, não dá para saber quanto falta: aparece como "resto n/d". Nenhum job da fila tem `est_min`.

### Athena: fila `gpu3_queue.json` (hold / pausado / cancelado)

| família | jobs | status | base(s) | GPU prevista | pico previsto (GB) | motivo (nota do job) | horas que faltariam (estimativa) |
|---|---|---|---|---|---|---|---|
| crescimento v3: 19 braços (cov_gate; lejepa/simclr/vicreg/barlow/byol/dino_fiel; ops_residual_widen/inception/dense/replace; spifil_data; control_lemonade; dense_rezero; whiten_softhebb_paper; replace_redo/repr; bootstrap_fullepoch; so2_eps) | 95 | hold | as 5 naturais | não definida | 38 (spifil_data: 14) | HOLD: ordem do usuário 18/11 19:30 | ~1.710 |
| crescimento v3: ae_so2 | 4 | 3 pausados (RS, aid, flowers) + 1 hold (coconut) | aid, coconut, flowers, RS | 2 / 3 | 14 | pausado entre nós; RS ainda tinha 5 de 8 filhos mortos por OOM de contenção | ~18 + resto n/d |
| crescimento v3: superpixels_prune | 5 | 2 pausados (RS na GPU 2, flowers na GPU 3) + 3 hold | as 5 naturais | 2 / 3 | 14 | pausado entre nós / HOLD 18/11 | ~54 + resto n/d |
| crescimento v2 (fix4/fix5) | 9 | 5 pausados (fix5_nossl: flowers, ham, aid, coconut, RS) + 4 hold (fix5 ham/coconut/aid, rs_fix4) | as 5 naturais | 2 / 3 | 12–42 | pausado entre nós / HOLD 18/11 | ~100 + resto n/d |
| crescimento v2 fix5, parasitas | 3 | cancelado | larvae, eggs, protozoan | — | 28–42 | CANCELADO: parasitas fora do trabalho (ordem permanente) | 0 (não volta) |
| GA v4 | 3 | hold | ham10000, flowers, coconut | não definida | 40 | HOLD: ordem do usuário 18/11 19:30 | ~15 |
| PNAS-CS v4 | 3 | hold | ham10000, flowers, RS | não definida | 34 | HOLD: ordem do usuário 18/11 19:30 | n/d (ham só tem 0,4 h parcial medido) |
| PNAS-CS antigo RS (retomada) | 1 | hold | RS | não definida | 34 | HOLD (já repetiu os 168 jobs copiados sem divergência) | resto n/d |
| buscas da Jaci retomadas (hybrid flowers e RS; lemonade flowers; lemonade semeado RS) | 4 | 1 pausado (hybrid flowers, GPU 3) + 3 hold | flowers, RS | 3 / não definida | 13 | pausado entre unidades / HOLD 18/11 | resto n/d |
| híbridos de outubro (s42 em pausa; s43/s44) | 8 | 2 pausados (aid s42 na GPU 3, coconut s42 na GPU 2) + 6 hold | aid, coconut, ham10000 | 2 / 3 | 4–10 | pausado entre unidades / HOLD (só testes; recomeça do zero) | ~55 + resto n/d |
| A2 (B0 smoke, B1 rs baseline/lowlr, B2 inits/seed_small) | 7 | 6 hold + 1 pausado (flowers b1_inits, GPU 2) | RS, flowers | 2 / não definida | 13–37 | HOLD 18/11 / pausado entre unidades | ~34 |
| **total athena (treino)** | **142** | | | | | | **~1.990 + restos n/d** |

### Testes (runner readout_x)

| item | runs | status | horas que faltariam (estimativa, teto) | fonte |
|---|---|---|---|---|
| excluídos do top-30% | 1.890 (1.381 por %, 509 com 100%) | fora da fila | ~1.540 h-job | `results/fila_excluidos_top30_20261119.txt` |
| interrompidos | 26 | interrompidos (rede universal) | ~7 | `results/interrompidos_universal_20261120.txt` |
| resto da fila top-30% | 257 (644 − 387 feitos) | na fila | ~155 (mistura de % e 100%, a 0,6 h cada) | `fila_prioridade.txt` |
| curva protozoan_raw spifil_sem_bp | 1 curva | parada | n/d (parasita, fora da regra atual) | runner log |
| avaliação cruzada da rede universal | faltam 10 encoders (35 de 45 prontos) e 15 linhas de eval | pendente | n/d | `queues/logs/ucross_*.log` |
| **total testes** | **~2.200** | | **~1.700 h-job** | |

### Jaci GPU 0 (fonte: claude_GA_JACI, a partir de `FILA_E_INSTRUCOES.md` e dos `search_state` com done=false; horas = estimativa grosseira)

| família | jobs | status | base(s) | pico previsto (GB) | motivo | horas que faltariam (estimativa) |
|---|---|---|---|---|---|---|
| GA híbrido search_v3 (11 buscas) | 1.300 feitos | done=false; paradas entre jobs em 19/11 | 11 bases | 14–24 | Jaci liberada 19/11; "pare tudo" 20/11 | ~0 se convergidas; até ~20–30 por base para mais 1 rodada |
| LEMONADE aid | 2 feitos | pausado 16/11 03:00 e nunca retomado | aid | ~20 | OOM no LEMONADE RS; a fila esperava o ham | ~45–50 |
| LEMONADE protozoan | 0 | nunca rodou | protozoan | ~14 | parasitas no fim; regra "parasitas não treinam" | ~30 (não deve rodar) |
| LEMONADE coconut | 24 feitos | done=false, parado | coconut | ~20 | liberação da Jaci | ~15–25 |
| buscas semeadas F3 (modehb_seeded) | 0 | nunca rodaram | flowers, RS, ham, aid, coconut | 12–24 | esperavam a busca da mesma base | ~125–250 (25–50 por base) |
| LEMONADE semeado, exceto RS | 0 | nunca rodou | flowers, ham, aid, coconut | 12–24 | esperavam a busca da mesma base | ~40–120 (10–30 por base) |
| GA v4 | 20 feitos (RS) | RS parado 18/11 19:17; aid/ham/flowers/coconut nunca rodaram | RS (+4 bases) | 24–40 | liberação da Jaci | sem medida (RS levou 4,9 h em 20 jobs) |
| cadeias v3_jaci | nós feitos: aid 16, ham 8, coconut 3, flowers 1 | interrompidas 18–19/11 | aid, ham, coconut, flowers (+ RS não iniciado) | ? | liberação; o trabalho migrou para o athena | não estimável |
| **total Jaci** | | | | | | **~280–750 + itens sem estimativa** |

Na Jaci não há fila pendente de híbridos de outubro. Todas as buscas pararam entre jobs, com o estado preservado; dá para retomar com `--resume`.

## Orçamento (preço de nuvem por GPU-hora, tabela do usuário em 21/11/2026)

Preços por GPU: **L40S 48 GB = US$ 1,06/h** (athena, GPUs 2 e 3 → ×2) · **RTX PRO 6000 96 GB = US$ 2,34/h** (Jaci, 1 GPU).
Obs.: o `nvidia-smi` do athena identifica as placas como RTX A6000 (48 GB); usei o preço da L40S, como pedido.

| conta | athena (L40S) | Jaci (RTX PRO 6000) | total |
|---|---|---|---|
| **GPU ocupada** (união dos intervalos; o que de fato foi usado) | 254,9 h × 1,06 = **US$ 270** | 92,5 h × 2,34 = **US$ 216** | **US$ 487** |
| aluguel do período inteiro (GPU reservada o tempo todo) | 122,5 h × 2 GPUs × 1,06 = **US$ 260** | 114,9 h × 2,34 = **US$ 269** | **US$ 528** |
| soma das durações dos jobs (como se cada job tivesse a própria GPU) | 1.115,5 h × 1,06 = US$ 1.182 | 881,2 h × 2,34 = US$ 2.062 | US$ 3.244 |

Leitura: o custo real fica entre **~US$ 490 e ~US$ 530** (as duas primeiras linhas); a terceira é teto, só valeria se
cada job rodasse sozinho numa GPU. Períodos: athena 15/11 12:46 → 20/11 15:15 UTC; Jaci 14/11 → 18/11 (−03).
O athena antes de 15/11 (06–13/11, 34,6 h estimadas) entrou na linha "GPU ocupada", mas não no período alugado.

### Orçamento corrigido (21/11): preço real do athena e GPU alugada o período inteiro

Preço real das placas do athena: **RTX 6000 Ada 48 GB = US$ 1,16/h por GPU** (substitui a L40S da tabela acima).
Conta pelo **período inteiro de treino** (as GPUs não pararam durante os GAs; é o que se paga ao alugar):

| máquina / GPU | período | horas | preço/h | custo |
|---|---|---|---|---|
| athena GPU 2 (RTX 6000 Ada) | 15/11 12:46 → 20/11 15:15 UTC | 122,5 h | 1,16 | **US$ 142** |
| athena GPU 3 (RTX 6000 Ada) | 17/11 02:08 → 20/11 15:14 UTC | 85,1 h | 1,16 | **US$ 99** |
| Jaci GPU 0 (RTX PRO 6000 96 GB) | 14/11 00:21 → 18/11 19:14 (−03) | 114,9 h | 2,34 | **US$ 269** |
| **total** | | **322,5 GPU-h** | | **US$ 510** |

Se a GPU 3 contar desde 15/11 junto com a GPU 2 (2 × 122,5 h): athena US$ 284, total **US$ 553**.
Fora da conta: a fase antiga do athena (06–13/11, ~34,6 GPU-h estimadas, ≈ US$ 40).

# Meta-fitness round: status (16/12/2026)

GA, MO-DEHB and LEMONADE (H-MODEHB) with unsupervised cluster metrics + FLOPs as objectives; kappa never used for selection. Every search starts from SPiFiL.
Counts from the 05:17 UTC report (ham10000 with mask counted live on Odin). Durations are rough estimates; GA/H-MODEHB durations measured on Jaci (GA 9-20 h, H-MODEHB 13-22 h per job), the rest inferred from queues.

## Table 1: status per dataset

| Dataset | Mask | GA (of 7) | MO-DEHB (of 8) | LEMONADE / H-MODEHB (of 8) |
|---|---|---|---|---|
| helminth_eggs | yes | 7 done | 0, >3 days | 2, >3 days |
| helminth_larvae | yes | 7 done | 0, >3 days | 0, >3 days |
| protozoan_cysts | yes | 7 done | 0, ~1 week (queue) | 1, ~1 week (queue) |
| coffee | not needed | 7 done | 0, weeks | 1, weeks |
| coconut_trees | not needed | 7 done | 0, weeks (not started) | 0, weeks (not started) |
| ham10000 | no (kept) | 3, ~2-3 days | 0, ~1-2 days | 2, ~1-2 days |
| ham10000_mask (Odin) | yes | 0 (3 running), ~2-3 days | not queued | not queued |
| ORBITaL-Net (Jaci, 5% train) | yes | 0 (queued), ~9-10 days | 0 (queued), ~3-5 days | 0 (queued), ~3-5 days |

## Table 2: individuals generated per GA

Notation `A (B) / C`, e.g. `1161 (885) / 25` (rankme on eggs):

- **A = 1161**: individuals (architectures) the GA generated and evaluated, cache hits excluded.
- **B = 885**: of those, how many succeeded and got a metric score; the remaining 276 failed (error or out of memory).
- **C = 25**: generations run (~46 individuals per generation).

| GA | eggs | larvae | protozoan | coffee | coconut | ham10000 | ham10000_mask |
|---|---|---|---|---|---|---|---|
| rankme | 1161 (885) / 25 | 4066 (2521) / 83 | 963 (636) / 21 | 883 (522) / 19 | 1222 (660) / 26 | 2537 (1285) / 51 | 3460 rows (running) |
| twonn_id | 1613 (1400) / 34 | 1019 (853) / 22 | 1164 (858) / 25 | 1483 (931) / 31 | 1120 (668) / 24 | 2140 (1083) / 44 | 4871 rows (running) |
| cluster_learnability | 1510 (1100) / 32 | 1716 (1334) / 36 | 1563 (1067) / 33 | 1735 (1292) / 36 | 1565 (1083) / 33 | 2040 (889) / 42 | 4064 rows (running) |
| selfcluster | 1661 (1096) / 35 | 2266 (1332) / 47 | 1112 (606) / 24 | 1933 (1351) / 40 | 1271 (850) / 27 | 288 (73) / 7 (running) | queued |
| mutual_knn | 2362 (1435) / 49 | 1916 (1381) / 40 | 1413 (954) / 30 | 983 (553) / 21 | 1724 (928) / 36 | queued | queued |
| clid_derived | 999 (805) / 21 | 1850 (1524) / 37 | 1000 (701) / 20 | 1150 (759) / 23 | 2200 (1359) / 44 | queued | queued |
| multi_objective | 1462 (887) / 31 | 1616 (1052) / 34 | 1713 (1029) / 36 | 2133 (1134) / 44 | 1615 (896) / 34 | queued | queued |

ham10000_mask counts are raw rows of results.csv (may include cache hits).

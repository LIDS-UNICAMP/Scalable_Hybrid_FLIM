# Hybrid SPiFiL — κ de TESTE com o SVM ORIGINAL do repositório vs modelos grandes
_Atualizado: 19/11 11:40. SVM original = core.svm.fit_svm (SVC linear, C=100, sem scaler) no embedding do modelo, mesmo protocolo dos FMs. Coluna cov_head = leitura do fitness (C=100). Seleção na validação; teste só reportado._

## aid

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **AIMv2** (congelado) | 0.979 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 0.970 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.916 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.898 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.888 | — | — | — | — | FM | baseline |
| c00001 | 0.663 | nan | 0.666 | 200 | 23k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00002 | 0.618 | 0.812 | 0.761 | 200 | 360k | small | hybrid C100_kw1 (modehb_hybrid) |

## coconut_trees

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **ConvNeXtV2-pico** (congelado) | 0.792 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.785 | — | — | — | — | FM | baseline |
| **AIMv2** (congelado) | 0.737 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 0.685 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.671 | — | — | — | — | FM | baseline |
| c00007 | 0.826 | nan | 0.790 | 5 | 1477k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.813 | 0.695 | 0.646 | 200 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.813 | 0.695 | 0.646 | 100 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.813 | nan | 0.646 | 15 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.813 | nan | 0.646 | 5 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.813 | 0.695 | 0.763 | 100 | 22k | tiny | hybrid C0.1_kw0.75 (modehb_hybrid_C01_2350) |
| c00001 | 0.813 | 0.695 | 0.646 | 45 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.810 | nan | 0.762 | 5 | 991k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.807 | nan | 0.760 | 15 | 991k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.807 | 0.772 | 0.760 | 45 | 991k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00016 | 0.807 | 0.762 | 0.790 | 5 | 1951k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00015 | 0.802 | 0.731 | 0.761 | 5 | 1043k | medium | hybrid C100_kw1 (modehb_hybrid) |

## eggs

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **DINOv2** (congelado) | 0.988 | — | — | — | — | FM | baseline |
| **AIMv2** (congelado) | 0.985 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.976 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.948 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.944 | — | — | — | — | FM | baseline |
| c00012 | 0.926 | nan | 0.920 | 5 | 2018k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00032 | 0.904 | 0.957 | 0.926 | 5 | 1701k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00006 | 0.896 | 0.973 | 0.941 | 5 | 753k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00026 | 0.879 | nan | 0.893 | 5 | 328k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00024 | 0.873 | 0.972 | 0.945 | 5 | 1851k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00020 | 0.873 | 0.948 | 0.920 | 5 | 2344k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00016 | 0.872 | 0.942 | 0.917 | 5 | 1757k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00014 | 0.871 | 0.943 | 0.906 | 5 | 536k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00019 | 0.860 | nan | 0.934 | 5 | 863k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00023 | 0.856 | nan | 0.916 | 5 | 881k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00002 | 0.853 | 0.881 | 0.889 | 100 | 562k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00031 | 0.849 | nan | 0.925 | 5 | 704k | small | hybrid C100_kw1 (modehb_hybrid) |

## eggs_raw

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| c00026 | 0.837 | nan | 0.875 | 5 | 328k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00025 | 0.823 | 0.904 | 0.886 | 5 | 133k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00030 | 0.782 | nan | 0.880 | 5 | 431k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00012 | 0.760 | nan | 0.815 | 5 | 2018k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00007 | 0.756 | nan | 0.829 | 5 | 1281k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00014 | 0.742 | nan | 0.798 | 5 | 536k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00019 | 0.718 | nan | 0.860 | 5 | 863k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00016 | 0.709 | nan | 0.824 | 5 | 1757k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00004 | 0.684 | 0.922 | 0.896 | 200 | 1697k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00004 | 0.654 | 0.918 | 0.891 | 100 | 1697k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00009 | 0.653 | 0.708 | 0.632 | 5 | 9k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00031 | 0.651 | nan | 0.857 | 5 | 704k | small | hybrid C100_kw1 (modehb_hybrid) |

## flowers

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **AIMv2** (congelado) | 0.979 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 0.976 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.930 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.878 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.872 | — | — | — | — | FM | baseline |
| c00043 | 0.751 | nan | 0.739 | 100 | 284k | tiny | lemonade C100_kw1 (modehb_lemonade) |
| c00043 | 0.745 | 0.836 | 0.769 | 200 | 284k | tiny | lemonade C100_kw1 (modehb_lemonade) |
| c00064 | 0.735 | 0.781 | 0.763 | 5 | 1630k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00014 | 0.677 | nan | 0.784 | 5 | 327k | small | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00030 | 0.665 | nan | 0.741 | 15 | 381k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00029 | 0.658 | nan | 0.772 | 15 | 234k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00016 | 0.658 | nan | 0.744 | 5 | 2138k | huge | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00001 | 0.656 | 0.624 | 0.614 | 100 | 21k | tiny | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00043 | 0.653 | nan | 0.729 | 15 | 284k | tiny | lemonade C100_kw1 (modehb_lemonade) |
| c00001 | 0.649 | 0.637 | 0.626 | 200 | 21k | tiny | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00001 | 0.638 | nan | 0.653 | 100 | 21k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00086 | 0.636 | nan | 0.729 | 15 | 286k | tiny | lemonade C100_kw1 (modehb_lemonade) |

## ham10000

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **AIMv2** (congelado) | 0.724 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 0.701 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.595 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.492 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.485 | — | — | — | — | FM | baseline |
| c00089 | 0.575 | nan | 0.604 | 100 | 1085k | medium | lemonade C100_kw1 (modehb_lemonade) |
| c00001 | 0.511 | nan | 0.466 | 45 | 20k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.511 | nan | 0.441 | 100 | 20k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00007 | 0.503 | nan | 0.515 | 45 | 1272k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00002 | 0.502 | nan | 0.560 | 100 | 409k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00025 | 0.501 | nan | 0.582 | 45 | 170k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.496 | nan | 0.460 | 15 | 20k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00006 | 0.493 | nan | 0.579 | 15 | 755k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00025 | 0.493 | nan | 0.579 | 100 | 170k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00020 | 0.483 | nan | 0.584 | 15 | 2535k | huge | hybrid C100_kw1 (modehb_hybrid) |
| c00002 | 0.480 | nan | 0.573 | 45 | 409k | small | hybrid C100_kw1 (modehb_hybrid) |
| c00020 | 0.480 | nan | 0.583 | 45 | 2535k | huge | hybrid C100_kw1 (modehb_hybrid) |

## larvae

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **AIMv2** (congelado) | 1.000 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 1.000 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.933 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.919 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.906 | — | — | — | — | FM | baseline |
| c00029 | 0.889 | nan | 0.917 | 5 | 92k | tiny | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00003 | 0.858 | 0.967 | 0.935 | 200 | 1341k | medium | lemonade C100_kw1 (modehb_lemonade) |
| c00002 | 0.858 | 0.851 | 0.917 | 200 | 594k | small | lemonade C100_kw1 (modehb_lemonade) |
| c00003 | 0.858 | 0.967 | 0.935 | 100 | 1341k | medium | lemonade C100_kw1 (modehb_lemonade) |
| c00003 | 0.858 | 0.967 | 0.935 | 45 | 1341k | medium | lemonade C100_kw1 (modehb_lemonade) |
| c00003 | 0.858 | nan | 0.935 | 5 | 1341k | medium | lemonade C100_kw1 (modehb_lemonade) |
| c00007 | 0.851 | nan | 0.935 | 5 | 1302k | medium | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00036 | 0.833 | nan | 0.919 | 5 | 2034k | huge | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00016 | 0.812 | nan | 0.917 | 5 | 1814k | huge | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00002 | 0.808 | 0.917 | 0.921 | 100 | 594k | small | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |
| c00002 | 0.808 | 0.900 | 0.902 | 100 | 594k | small | lemonade C100_kw1 (modehb_lemonade) |
| c00034 | 0.800 | nan | 0.950 | 5 | 331k | small | hybrid C0.1_kw0.75 (modehb_hybrid_C01_final) |

## larvae_raw

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| c00001 | 0.509 | nan | 0.655 | 45 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.509 | 0.531 | 0.655 | 100 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.509 | 0.531 | 0.655 | 5 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.495 | 0.480 | 0.659 | 200 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.495 | nan | 0.659 | 15 | 22k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.495 | nan | 0.658 | 15 | 22k | tiny | hybrid C0.1_kw0.75 (modehb_hybrid_C01_2350) |
| c00003 | 0.454 | 0.740 | 0.810 | 200 | 1355k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.442 | 0.799 | 0.829 | 100 | 1355k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.430 | 0.780 | 0.829 | 45 | 1355k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.430 | 0.760 | 0.863 | 15 | 1355k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00003 | 0.430 | 0.775 | 0.825 | 5 | 1355k | medium | hybrid C100_kw1 (modehb_hybrid) |
| c00002 | 0.357 | 0.509 | 0.627 | 200 | 594k | small | hybrid C100_kw1 (modehb_hybrid) |

## protozoan_raw

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| c00001 | 0.298 | nan | 0.389 | 45 | 19k | tiny | hybrid C100_kw1 (modehb_hybrid) |
| c00001 | 0.261 | nan | 0.378 | 5 | 19k | tiny | hybrid C100_kw1 (modehb_hybrid) |

## remote_sensing

| modelo | κ teste SVM original | κ teste cov_head | κ val (fitness) | fid | params | estrato | busca |
|---|---|---|---|---|---|---|---|
| **AIMv2** (congelado) | 0.746 | — | — | — | — | FM | baseline |
| **DINOv2** (congelado) | 0.719 | — | — | — | — | FM | baseline |
| **ResNet-50** (congelado) | 0.704 | — | — | — | — | FM | baseline |
| **I-JEPA** (congelado) | 0.698 | — | — | — | — | FM | baseline |
| **ConvNeXtV2-pico** (congelado) | 0.655 | — | — | — | — | FM | baseline |
| c00048 | 0.639 | 0.657 | 0.534 | 5 | 1418k | P2 | pnas_cs C100_kw1 (pnas_cs) |
| c00008 | 0.638 | nan | 0.583 | 15 | 1384k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00008 | 0.633 | 0.671 | 0.591 | 100 | 1384k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00008 | 0.612 | 0.671 | 0.584 | 200 | 1384k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00008 | 0.612 | 0.685 | 0.584 | 45 | 1384k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00002 | 0.606 | nan | 0.577 | 15 | 1384k | medium | lemonade_seeded C100_kw1 (modehb_lemonade_seeded) |
| c00002 | 0.605 | nan | 0.591 | 45 | 1384k | medium | lemonade_seeded C100_kw1 (modehb_lemonade_seeded) |
| c00057 | 0.605 | nan | 0.562 | 15 | 1398k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00041 | 0.604 | nan | 0.597 | 15 | 2275k | large | lemonade_seeded C100_kw1 (modehb_lemonade_seeded) |
| c00008 | 0.599 | 0.693 | 0.577 | 5 | 1384k | P1 | pnas_cs C100_kw1 (pnas_cs) |
| c00069 | 0.592 | nan | 0.548 | 5 | 3280k | xl | lemonade_seeded C100_kw1 (modehb_lemonade_seeded) |
| c00015 | 0.576 | nan | 0.576 | 45 | 3136k | xl | lemonade_seeded C100_kw1 (modehb_lemonade_seeded) |

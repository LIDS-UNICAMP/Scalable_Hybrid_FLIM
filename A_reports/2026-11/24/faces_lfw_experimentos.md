# Reconhecimento facial (LFW): todos os experimentos até 24/11/2026

**REGRA (usuário, 24/11/2026): daqui em diante a nota oficial é só a do protocolo do artigo** (arXiv 2507.03541: LFW deepfunneled, 13.233 fotos, 5.749 pessoas, todos os pares, recorte central 112). O LFW não é mais dividido em splits.

**Histórico:** antes existia uma linha de trabalho feita direto em cima dos splits do LFW (901 pessoas com ≥3 fotos; treino 4.794 / validação 1.406 / teste 1.406). Os resultados foram ruins: nenhuma rede nossa passou de ROC-AUC 0,6 (melhor 0,591; seção 1). Os 26 pesos (`encoder.pt`) dessa fase foram apagados em 24/11 a pedido do usuário; métricas, configurações e logs ficaram. Lista: `artifacts/face_models/logs/pesos_lfw_split1_apagados_20261124.txt`, no worktree Codex. As colunas "split1" abaixo são só histórico.

Resumo, na nota oficial: o nosso maior ROC-AUC é do **04_aid ArcFace supervisionado no CASIA, 0,834** (oficiais: ~0,997). O nosso maior TMR @ FMR 0,01% é do **04_aid AdaFace supervisionado no CASIA, 6,36%** (oficiais: ~99%). Entre os sem rótulo, o maior ROC-AUC é do 04_aid ArcFace-SSL no WebFace4M, 0,758.

Métricas: só ROC-AUC e TMR @ FMR (regra do usuário, 23/11). Código e artefatos ficam no worktree Codex (`.../files-pasted-by-the-user-melhores/work/Scalable_Hybrid_FLIM`). A tabela detalhada está em `reports/faces_lfw_resultados.md`.

## Como medimos

| Leitura | O que é |
|---|---|
| **split1** (só histórico) | LFW funneled, 901 pessoas com ≥3 fotos; teste com 1.406 fotos, **todos** os pares (5.061 genuínos, 982.654 impostores); recorte central 112. |
| **Artigo** (nota oficial) | Protocolo do arXiv 2507.03541: LFW deepfunneled, 13.233 fotos, todos os pares, recorte central 112. Na coluna "c/ diagonal", cada foto contra ela mesma conta como genuíno, como no código dos autores. |
| **Validação** (só durante o treino) | 1.000 pessoas da **própria base de treino** × 2 fotos (1.000 pares genuínos + 1.000 impostores). O log chama de `casia_holdout` em todas as bases. É otimista, porque essas pessoas também aparecem no treino, e **não é comparável entre bases diferentes**. |

TMR @ FMR 1% = fração de pares da mesma pessoa aceitos quando o limiar deixa passar 1% dos pares de pessoas diferentes.

## 1. Treino só no LFW (21–23/11), interrompido

Redes do GA (SPiFiL + AE/SSL) treinadas direto no LFW, com o rosto recortado por Viola-Jones. Nenhuma passou de ROC-AUC 0,6. O usuário mandou parar tudo ("não treine mais LFW", 23/11).

| Modelo | Params | split1 ROC-AUC | TMR @ FMR 1% |
|---|---|---|---|
| 04_aid c00065 (melhor desta fase) | 159 mil | 0,591 | 2,87% |
| 01_flowers c00062 | 135 mil | 0,569 | 2,04% |
| 03_ham10000 B1g0c05 | 603 mil | 0,571 | 1,86% |
| 07_larvae c00055 | 23 mil | 0,560 | 1,62% |
| *FMs congelados, para comparação:* | | | |
| OpenCLIP ViT-H/14 (imagem inteira) | 632 M | 0,999 | 98,56% |
| CLIP ViT-L/14-336 (imagem inteira) | 304 M | 0,999 | 97,83% |
| DINOv2-giant (rosto VJ) | 1,1 B | 0,842 | 11,93% |
| ResNet-50 (imagem inteira) | 23,5 M | 0,812 | 8,61% |

## 2. Reprodução do artigo AFRvsVLM (23/11): feita

Tabela 3 do arXiv 2507.03541, TMR @ FMR 0,01% no LFW deepfunneled. Os 9 números batem com os do artigo, com diferença de até 0,1 ponto.

| TMR @ FMR 0,01% (nós / artigo) | recorte 112 | 160 | 250 |
|---|---|---|---|
| ArcFace IR-101 WebFace4M | 98,96 / 98,86 | 99,18 / 99,14 | 32,87 / 32,88 |
| AdaFace IR-101 WebFace4M | 99,04 / 98,99 | 99,26 / 99,24 | 56,15 / 56,22 |
| AdaFace IR-101 WebFace12M | 99,14 / 99,09 | 99,29 / 99,27 | 77,28 / 77,31 |

O que fez bater: usar a versão deepfunneled do LFW, o recorte central, o redimensionamento bicúbico e contar a diagonal como genuíno.

## 3. ArcFace/AdaFace oficiais com o nosso backbone SPiFiL

A receita é a oficial: SGD com lr 0,1, batch 1024, fp16 e flip. ArcFace usa s=64, m=0,5 e 20 épocas; AdaFace usa m=0,4, h=0,333 e 26 épocas. As fotos são as oficiais já alinhadas em 112×112, sem Viola-Jones, e o embedding tem 512 dimensões.

### 3a. Cabeça Flatten (23/11): interrompida

A cabeça BN-Dropout-Flatten-FC tinha 12 M de parâmetros no aid e 56 M no ham, quase tudo no Flatten. Foi parada a pedido do usuário para trocar a cabeça, embora o treino ainda estivesse melhorando. Os runs foram apagados em 24/11, também a pedido dele.

### 3b. Cabeça GeM no CASIA (23–24/11): concluídos

Cabeça nova: BN2d → 3 convoluções separáveis com stride 2 → GeM → Linear 1024→512 + BN. O modelo inteiro ficou com 1,34 M de parâmetros no 04_aid e 1,47 M no 03_ham.

| Modelo (CASIA, supervisionado) | split1 ROC-AUC | split1 TMR @ FMR 1% | Artigo ROC-AUC | Artigo TMR @ FMR 0,01% (c/ diagonal) |
|---|---|---|---|---|
| 04_aid ArcFace | 0,714 | 8,8% | **0,834** | 4,91% |
| 03_ham ArcFace | 0,667 | 4,3% | 0,805 | 4,25% |
| 03_ham AdaFace | 0,654 | 1,7% | 0,778 | 2,76% |
| 04_aid AdaFace | 0,621 | 6,2% | 0,815 | **6,36%** |

## 4. Self-supervised (estilo SimCLR, sem rótulo) com perda ArcFace/AdaFace

Cada foto vira duas versões diferentes, e o modelo aprende que as duas são a mesma imagem. Os rótulos só entram na validação e no teste.

Correções no caminho, todas feitas a pedido do usuário:

| Tentativa | O que aconteceu |
|---|---|
| SGD, lr 0,1 | Explodiu na 1ª época: ROC-AUC 0,52 na validação, igual ao acaso. |
| SGD, lr 0,0001 | Estagnou em ROC-AUC ~0,60. |
| **AdamW (receita do GA): lr 1e-3 na cabeça, 1e-4 no encoder SPiFiL, poly** | O AdaFace-SSL funcionou. |
| ArcFace-SSL com s=64, m=0,5 | Colapsou: todas as fotos foram para o mesmo ponto (rank 1 de 512) e o ROC-AUC caiu para 0,51. |
| **ArcFace-SSL com s=16, m=0,2** | Funcionou. |

### Resultados SSL concluídos

| Modelo (sem rótulo) | Treino | split1 ROC-AUC | split1 TMR @ FMR 1% | Artigo ROC-AUC | Artigo TMR @ FMR 0,01% (c/ diagonal) |
|---|---|---|---|---|---|
| **04_aid AdaFace-SSL** | CASIA | **0,786** | 11,4% | 0,742 | 3,21% |
| 04_aid ArcFace-SSL | WebFace4M | 0,774 | 11,6% | **0,758** | 3,18% |
| 03_ham ArcFace-SSL | CASIA | 0,771 | **11,6%** | 0,747 | 3,18% |
| 03_ham AdaFace-SSL | CASIA | 0,766 | 10,6% | 0,746 | 3,28% |
| 04_aid ArcFace-SSL | CASIA | 0,711 | 6,3% | 0,686 | 2,94% |

## 5. Comparação com os oficiais (ponto do artigo: TMR @ FMR 0,01%, recorte 112, c/ diagonal)

| Modelo | Params | Treino | TMR @ FMR 0,01% |
|---|---|---|---|
| AdaFace oficial | 65 M | WebFace12M | 99,09% |
| AdaFace oficial | 65 M | WebFace4M | 98,99% |
| ArcFace oficial | 65 M | WebFace4M | 98,86% |
| 04_aid AdaFace (nosso melhor neste ponto) | 1,3 M | CASIA | 6,36% |
| 04_aid ArcFace | 1,3 M | CASIA | 4,91% |
| Melhor SSL nosso | 1,3–1,5 M | CASIA / WebFace4M | ~3,2% |

## 6. Problemas encontrados e corrigidos

- **NaN no fim da 1ª época da cabeça GeM.** As convoluções sem ativação passavam do limite do fp16. Correção: a cabeça roda em fp32 e o treino aborta se a loss não for finita.
- **03_ham ArcFace no MS1MV3 travado das épocas 3 a 7.** O expoente aprendível do GeM subiu até 7,4. Isso transformou o gradiente em infinito, o GradScaler zerou a escala e todos os passos passaram a ser pulados. Correção: expoente limitado a no máximo 6, mais uma trava que aborta se a escala do GradScaler cair abaixo de 1. O treino foi retomado do checkpoint e voltou a aprender (loss 30,2 → 24,3).
- **Falta de memória no ajuste inicial do SPiFiL.** Ele pede ~10 GB no 03_ham e ~21 GB no 04_aid. Correção: uma fila que lança um treino de cada vez, só quando há memória livre.

## 7. Em treino em 24/11 à tarde (validação da própria base, otimista; não comparar entre bases)

| Modelo | Tipo | Treino | Época | ROC-AUC val | TMR @ FMR 1% val |
|---|---|---|---|---|---|
| 03_ham ArcFace | supervisionado | MS1MV3 | 10/20 | 0,938 | 62,3% |
| 03_ham ArcFace-SSL | sem rótulo | WebFace4M | 5/20 | 0,749 | 17,0% |
| 03_ham AdaFace-SSL | sem rótulo | WebFace4M | 6/20 | 0,747 | 21,8% |
| 03_ham AdaFace | supervisionado | MS1MV3 | 8/26 | 0,683 (caindo desde 0,832 na ép. 1) | 12,3% |
| 04_aid AdaFace-SSL | sem rótulo | WebFace4M | começando | — | — |
| 04_aid ArcFace | supervisionado | WebFace4M | começando | — | — |

**Com YAML pronto, mas fora de fila (5):**
- 04_aid AdaFace, 03_ham ArcFace e 03_ham AdaFace supervisionados no WebFace4M;
- 04_aid ArcFace e AdaFace no MS1MV3.

## 8. Bases de treino

| Base | Fotos / pessoas | Onde |
|---|---|---|
| CASIA-WebFace 112 | 490.623 / 10.572 | `/exps/moliveira/datasets/casia_webface_112` |
| MS1MV3 112 | 5.179.510 / 93.431 | `/exps/moliveira/datasets/ms1mv3_112` |
| WebFace4M 112 (cópia `gaunernst`, contagem igual à oficial) | 4.235.242 / 205.990 | `/exps/moliveira/datasets/webface4m_112` |
| WebFace12M / 42M | — | Não há cópia pública; só com licença dos autores. |
| Glint360K | 17.091.657 / 360.232 (números oficiais) | Em download e conversão em `/dados/home/moliveira/datasets/glint360k_112`. |

## O que os resultados mostram

1. **Na nota oficial, o supervisionado ganha do sem rótulo** (ROC-AUC 0,834 contra 0,758). No split1 antigo era o contrário (0,714 contra 0,786). A causa não foi investigada.
2. **Para o 04_aid ArcFace-SSL, o WebFace4M foi melhor que o CASIA na nota oficial** (ROC-AUC 0,758 contra 0,686). É uma comparação só.
3. **Ainda não dá para dizer se o MS1MV3 é melhor que o CASIA:** nenhum modelo do MS1MV3 fez a prova do LFW, e as validações não são comparáveis entre bases.
4. **A distância para os oficiais continua enorme no ponto FMR 0,01%.** Eles têm ~50 vezes mais parâmetros (rede IR-101).

# Resultados: detecção de cópia-colagem em imagens científicas (Recod.ai/LUC)

Todos os números saem dos arquivos de resultado e podem ser regenerados com os scripts abaixo. As mesmas tabelas estão em LaTeX em [tabelas.tex](tabelas.tex), geradas por [gerar_tabelas.py](gerar_tabelas.py) (precisa de `\usepackage{booktabs}`).

| Etapa | Comando | Saída |
|---|---|---|
| Análise exploratória | `python eda.py` | `eda/` |
| Validação, todos os modelos | `python predict.py --run-dir <run> --split val --out resultados_val/<nome>.csv` | `resultados_val/*.metrics.json` |
| Teste, uma vez por modelo | `python predict.py --run-dir <run> --split test --out resultados_teste/<nome>.csv` (ou `sbatch slurm/test_all.sh`) | `resultados_teste/*.metrics.json` |
| Análise de erros | `python analise_erros.py resultados_teste/*.csv` | `resultados_teste/*.erros.json` |
| Tabelas | `python tabela_resultados.py` e `python gerar_tabelas.py` | `resultados.csv`, `tabelas.tex` |

Fora do cluster, o `predict.py` aceita `--data-root` e `--split-dir`, que substituem os caminhos gravados no `args.json`.

## 1. Dados e protocolo

| Partição | Casos | Autênticas | Forjadas | (suplementares) | Total |
|---|---|---|---|---|---|
| Treino (70%) | 1955 | 1663 | 1958 | 32 | 3621 |
| Validação (15%) | 420 | 357 | 420 | 9 | 777 |
| Teste (15%) | 420 | 357 | 421 | 7 | 778 |
| **Total** | 2795 | 2377 | 2799 | 48 | 5176 |

- **Dados:** só as imagens e máscaras de treino da competição, mais as suplementares. As suplementares também são divididas pelo `case_id`, então algumas caem na validação e no teste.
- **Divisão:** agrupada por `case_id` (a versão autêntica e a forjada de um caso ficam sempre juntas), estratificada pela classe, com semente 42. As listas estão em `splits/{train,val,test}.csv`.
- **Uso das partições:**
  - O treino ajusta os pesos. A aumentação usa flips horizontal e vertical e uma compressão JPEG com qualidade sorteada entre 75 e 100.
  - A validação escolhe a época, a arquitetura, o limiar, a área mínima e o modo de instância.
  - O teste foi rodado uma única vez por modelo, no fim.
- **Pré-treino (só dados públicos):**
  - CNN: `convnextv2_tiny.fcmae_ft_in22k_in1k`.
  - ViT: `nvidia/mit-b2` (ImageNet-1k).
- **Métrica:** o código oficial da competição, sem modificação (oF1 com casamento húngaro e escore S). As métricas complementares são acurácia, precisão, revocação, F1, AUC e matriz de confusão no nível da imagem, oF1 de localização, e F1, IoU e AUC no nível do pixel.

## 2. Análise exploratória

### Imagens
| Estatística | Autênticas | Forjadas |
|---|---|---|
| Imagens | 2377 | 2799 |
| Altura (mediana / máx.) | 512 / 3888 | 512 / 4417 |
| Largura (mediana / máx.) | 696 / 3888 | 696 / 4000 |
| Megapixels (mediana / P90) | 0,33 / 1,92 | 0,34 / 1,92 |
| Proporção > 3:1 | 12,9% | 13,6% |
| Tons de cinza | 46,8% | 46,9% |
| Canais 1 / 3 / 4 (RGBA) | 142 / 1448 / 787 | 170 / 1978 / 651 |
| Intensidade média (média ± dp) | 101,5 ± 74,3 | 102,1 ± 75,1 |
| Tamanhos distintos (total) | 811 | |

- **Não há atalho entre as classes:** autênticas e forjadas têm a mesma distribuição de tamanho, cor e intensidade.
- **O canal alfa não vaza a classe.** As imagens RGBA são mais comuns entre as autênticas, mas a leitura usa `IMREAD_COLOR`, que descarta esse canal.
- **A variação de tamanho é grande** (de 64 a 4.417 px). Como tudo é redimensionado para 512×512, as imagens grandes e as alongadas perdem detalhe.

### Máscaras (2.799 imagens forjadas, 8.803 regiões)
| Estatística | Valor |
|---|---|
| Máscaras por imagem: 1 / 2 / 3 / ≥4 | 1902 / 710 / 176 / 11 |
| Regiões conexas por imagem: 1 / 2 / 3–4 / ≥5 | 48 / 1533 / 764 / 454 |
| Imagens com ≥ 2 regiões | 98,3% |
| Área forjada (P10 / mediana / P90) | 0,4% / 2,8% / 14,4% |
| Área da região em px (P25 / mediana / P75) | 476 / 1842 / 7022 |
| Regiões com lado < 1 / < 3 células (8 px a 512) | 2,0% / 36,1% |
| Distância origem–cópia / diagonal (mediana) | 0,28 |
| Pares autêntica/forjada com mesmo tamanho | 2377 / 2377 |
| Pixels alterados fora / dentro da máscara | 0,2% / 47,6% |

- **As máscaras marcam a origem e a cópia.** 98% das forjadas têm 2 ou mais regiões, e só cerca de metade dos pixels dentro da máscara muda entre a versão autêntica e a forjada. Por isso o pós-processamento `single`, que gera uma máscara única por imagem, é muito melhor que separar um componente por instância.
- **As regiões são pequenas:** a mediana é 2,8% da imagem, e 36% das regiões ficam com menos de 3 células de 8 px de lado depois do resize. Isso justifica a Dice e a área mínima pequena, e prevê onde o modelo erra mais (seção 5).
- **As máscaras são confiáveis:** fora delas, só 0,2% dos pixels mudam.

Figuras: [eda/tamanhos.png](eda/tamanhos.png), [eda/mascaras.png](eda/mascaras.png), [eda/regioes.png](eda/regioes.png), [eda/distancia_copia.png](eda/distancia_copia.png), [eda/exemplos.png](eda/exemplos.png).

## 3. Validação (777 imagens)

Todas as linhas usam o pós-processamento escolhido na validação. As colunas de detecção (Acc, Prec, Rec, F1, AUC) são no nível da imagem.

| Modelo | S | oF1 loc. | Acc | Prec | Rec | F1 | AUC | F1 pixel | IoU pixel | AUC pixel |
|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXtV2-T + UperNet | 0,569 | 0,413 | 0,795 | 0,887 | 0,712 | 0,790 | 0,889 | 0,523 | 0,354 | 0,923 |
| SegFormer-B2 | 0,738 | 0,654 | 0,892 | 0,975 | 0,821 | 0,891 | 0,962 | 0,829 | 0,708 | 0,965 |
| **SegFormer-B2 + autocorr.** | **0,763** | **0,668** | **0,919** | 0,979 | **0,869** | **0,921** | **0,970** | **0,879** | **0,784** | 0,958 |

**O modelo final, escolhido pelo S na validação, é o SegFormer-B2 com autocorrelação.**

## 4. Ajuste e ablação

### Ablação (uma mudança por vez sobre o modelo completo)
| Variação | S val. | ΔS |
|---|---|---|
| SegFormer-B2 + autocorr. (completo) | 0,763 | — |
| sem autocorrelação | 0,738 | −0,025 |
| sem JPEG na aumentação | 0,774 | +0,011 |
| só BCE (sem Dice) | 0,753 | −0,010 |
| instâncias por componente conexo (`cc`) | 0,592 | −0,171 |
| área mínima de 2500 px | 0,654 | −0,109 |
| backbone CNN (ConvNeXtV2-T + UperNet, sem autocorr.) | 0,569 | −0,194 |

O erro-padrão de S é cerca de 0,015. As mudanças grandes, que passam desse ruído, são o backbone, o modo de instância e a área mínima. A autocorrelação ganha 0,025 na validação e se confirma no teste (+0,032). Sem JPEG (+0,011) e só BCE (−0,010) ficam dentro do ruído.

### Sensibilidade ao limiar e risco de sobreajuste
| Modelo | Modo | Limiar | Área | S escolhido | S (limiar 0,3–0,95) | S teste |
|---|---|---|---|---|---|---|
| ConvNeXtV2-T + UperNet | single | 0,95 | 100 | 0,569 | 0,549–0,569 | 0,585 |
| SegFormer-B2 | single | 0,8 | 50 | 0,738 | 0,734–0,738 | 0,731 |
| SegFormer-B2 + autocorr. | single | 0,8 | 50 | 0,763 | 0,760–0,763 | 0,763 |
| autocorr., sem JPEG | single | 0,6 | 50 | 0,774 | 0,768–0,774 | — |
| autocorr., só BCE | single | 0,5 | 50 | 0,753 | 0,695–0,753 | — |

- **Com Dice, o limiar quase não importa:** a variação de S entre os limiares fica abaixo do erro-padrão, porque as probabilidades saem quase binárias. Sem Dice (só BCE), o limiar pesa: S cai de 0,753 para 0,695.
- **Não há sinal de sobreajuste:** o S de teste fica no nível do de validação (−0,007, 0,000 e +0,016). O risco real estaria no modo de instância e na área mínima, que têm efeito grande. Mesmo assim, essas escolhas se mantiveram no teste.

## 5. Teste (778 imagens, rodado uma vez)

| Modelo | S | oF1 loc. | Acc | Prec | Rec | F1 | AUC | F1 pixel | IoU pixel | AUC pixel |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: tudo autêntico | 0,459 | 0,000 | — | — | — | — | — | — | — | — |
| Baseline: imagem inteira forjada | 0,046 | — | — | — | — | — | — | — | — | — |
| ConvNeXtV2-T + UperNet | 0,585 | 0,430 | 0,807 | 0,904 | 0,720 | 0,802 | 0,917 | 0,546 | 0,376 | 0,905 |
| SegFormer-B2 | 0,731 | 0,628 | 0,905 | 0,958 | 0,862 | 0,907 | 0,964 | 0,820 | 0,694 | 0,954 |
| **SegFormer-B2 + autocorr. (final)** | **0,763** | **0,661** | **0,927** | **0,972** | **0,891** | **0,929** | **0,981** | **0,875** | **0,777** | 0,947 |

### Matriz de confusão no nível da imagem (positivo = forjada)
| Modelo | TN | FP | FN | TP |
|---|---|---|---|---|
| ConvNeXtV2-T + UperNet | 325 | 32 | 118 | 303 |
| SegFormer-B2 | 341 | 16 | 58 | 363 |
| SegFormer-B2 + autocorr. | 346 | 11 | 46 | 375 |

O modelo final supera o baseline "tudo autêntico" por +0,304 de S. A CNN fica só +0,126 acima desse baseline.

### Análise de erros
Uma região é um componente conexo do GT, e conta como perdida quando a predição cobre menos de 10% dela. Uma máscara está fragmentada quando tem mais componentes previstos do que o GT.

| Erro / análise | ConvNeXtV2-T + UperNet | SegFormer-B2 | SegFormer-B2 + autocorr. |
|---|---|---|---|
| Falsos positivos em autênticas | 32/357 | 16/357 | 11/357 |
| Forjadas não detectadas | 118/421 | 58/421 | 46/421 |
| Regiões perdidas | 67,9% | 37,9% | 31,4% |
| ↳ lado < 3 células (459 regiões) | 75,2% | 54,9% | 55,8% |
| ↳ lado 3–10 células (539 regiões) | 64,9% | 35,6% | 26,0% |
| ↳ lado > 10 células (317 regiões) | 62,5% | 17,4% | 5,4% |
| Máscaras fragmentadas (nas detectadas) | 5,6% | 19,0% | 20,3% |
| Precisão / revocação de pixel (detectadas) | 0,908 / 0,378 | 0,832 / 0,715 | 0,919 / 0,729 |
| S em imagens ≤ 0,26 MP (329) | 0,606 | 0,771 | 0,804 |
| S em imagens de 0,26–1 MP (284) | 0,543 | 0,716 | 0,744 |
| S em imagens > 1 MP (165) | 0,617 | 0,678 | 0,715 |

- **O erro dominante são as regiões pequenas perdidas.** O modelo final perde 56% das regiões com menos de 3 células de lado (24 px depois do resize), contra 5% das grandes. Vem daí a revocação de pixel de 0,73 com precisão de 0,92: quando o modelo marca, quase sempre acerta, mas deixa partes de fora. As causas são o resize para 512, que encolhe regiões já pequenas, e o stride 8 da autocorrelação.
- **A autocorrelação ajuda nas regiões médias e grandes**, com perda de 26% contra 36% (3–10 células) e de 5% contra 17% (mais de 10 células). Nas pequenas ela não ajuda, porque não há células suficientes para casar a cópia com a origem.
- **Falsos positivos em autênticas são raros** (11 de 357). Basta um pixel errado para zerar o escore de uma imagem autêntica, e o limiar alto junto com a área mínima de 50 px controla isso.
- **As forjadas não detectadas** (46 de 421) são o segundo maior custo, porque cada uma vale 0 no escore.
- **As máscaras fragmentadas** (20%) não custam escore no modo `single`, que junta tudo numa máscara. No modo `cc` custariam, e por isso ele perde 0,17 de S.
- **As imagens grandes (> 1 MP) têm o pior S:** o resize para 512 descarta detalhe nelas.
- **A CNN quase não fragmenta** (5,6%), mas perde 68% das regiões. Ela só marca a parte mais evidente, com precisão alta e revocação de 0,38.

Os dados por imagem estão em `resultados_teste/*.por_imagem.csv`, para escolher exemplos de acerto e de erro para as figuras.

### Kaggle (teste oculto, notebook sem internet)
| Modelo | Privado | Público |
|---|---|---|
| SegFormer-B2 | 0,109 | 0,132 |
| SegFormer-B2 + autocorr. | 0,249 | 0,200 |

O S cai de ~0,76 no teste local para ~0,2 no Kaggle, sinal de que o teste oculto vem de outra distribuição. A autocorrelação mais que dobra o score lá. Isso indica que procurar regiões duplicadas na própria imagem generaliza melhor do que aprender a aparência das imagens de treino.

## 6. Custo computacional

| Modelo | Parâmetros | Épocas | Melhor época | Treino (h) | Inferência (s/img) | Total (s/img) |
|---|---|---|---|---|---|---|
| ConvNeXtV2-T + UperNet | 59,3 M | 30 | 23 | 3,49 | 0,168 | 0,231 |
| SegFormer-B2 | 27,3 M | 30 | 21 | 1,91 | 0,112 | 0,160 |
| SegFormer-B2 + autocorr. | 27,4 M | 30 | 19 | 2,25 | 0,132 | 0,182 |
| autocorr., sem JPEG | 27,4 M | 30 | 26 | 2,24 | 0,140 | 0,200 |
| autocorr., só BCE | 27,4 M | 30 | 17 | 2,14 | 0,133 | 0,187 |

- **Treino:** inclui a validação a cada época, numa Quadro RTX 8000 (48 GB), com imagens de 512×512, lote 4 e FP16.
- **Inferência:** em FP32 numa RTX 3050 Laptop (6 GB). O tempo inclui o pré-processamento e a interpolação de volta para a resolução original. O total soma o pós-processamento.
- **A autocorrelação custa pouco:** +70 mil parâmetros, +18% no tempo de treino e +0,02 s por imagem.

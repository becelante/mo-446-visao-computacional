# Trabalho 3: Detecção de cópia-colagem em imagens científicas

Segmentação das regiões duplicadas (copy-move) na competição [Recod.ai/LUC](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection). Comparamos um baseline clássico com três redes treinadas com BCE + Dice:

- **Baseline SIFT:** autocorrespondência de pontos SIFT na própria imagem, com RANSAC afim (Amerini et al., 2011).
- **ConvNeXtV2-T + UperNet:** uma CNN.
- **SegFormer-B2:** um ViT.
- **SegFormer-B2 + autocorrelação:** o mesmo ViT com um módulo que procura, nas features da própria imagem, regiões quase idênticas (inspirado na BusterNet).

| Modelo | S validação | S teste | Kaggle (privado / público) |
|---|---|---|---|
| Baseline: tudo autêntico | 0,459 | 0,459 | — |
| Baseline: SIFT | 0,605 | 0,595 | — |
| ConvNeXtV2-T + UperNet | 0,569 | 0,585 | — |
| SegFormer-B2 | 0,738 | 0,731 | 0,109 / 0,132 |
| **SegFormer-B2 + autocorrelação** | **0,763** | **0,763** | **0,249 / 0,200** |

S é o escore oficial da competição (oF1 com casamento húngaro). As tabelas do relatório estão em [relatorio/tabelas.tex](relatorio/tabelas.tex), a análise exploratória em [eda/](eda) e as predições do modelo final no teste em [predicoes_teste.csv](predicoes_teste.csv).

## Como rodar

Com `uv sync` feito na raiz do repositório, baixe os dados da competição para esta pasta (precisa de login no Kaggle e de aceitar as regras na aba *Data*):

```bash
uv run kaggle competitions download -c recodai-luc-scientific-image-forgery-detection
unzip -q recodai-luc-*.zip -d recodai-luc-scientific-image-forgery-detection && rm recodai-luc-*.zip
```

E rode, a partir desta pasta:

```bash
uv run python testes.py                    # testes rápidos (~2 min)
uv run python 1_analise_exploratoria.py    # Etapa 1 -> eda/
bash train.sh                              # Etapas 2 a 4: 2_baselines.py, 3_treino.py e 4_ajuste_validacao.py
bash predict.sh                            # Etapa 5: 5_teste.py e escore.py -> predicoes_teste.csv
uv run python 6_analise_erros.py           # -> resultados_*/<modelo>.erros.json
uv run python 7_tabelas.py                 # -> relatorio/tabelas.tex
uv run python 8_exportar_kaggle.py         # Etapa 6 -> kaggle/upload/
uv run python 9_extras.py                  # extras: robustez e mapas do modelo -> extras/
```

Modelos, hiperparâmetros, ablação e grades de ajuste ficam em [pipeline/config.py](pipeline/config.py). Cada passo pula o que já existe (um modelo treinado, um pós-processamento ajustado, uma predição no teste): apague o arquivo ou a pasta em `runs/` para refazer. Os pesos (`*.pt`) e os modelos exportados (`*.ts`) passam de 100 MB e ficam só no disco local.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `1_analise_exploratoria.py` ... `9_extras.py` | Um script por etapa; cada um chama o `pipeline/step_*` de mesmo número |
| `escore.py` | S do `predicoes_teste.csv` com a métrica oficial |
| `testes.py` | Testes rápidos e cada etapa rodada em poucas imagens |
| `pipeline/config.py` | Caminhos, partição, modelos, treino, ablação e grades |
| `pipeline/step_*.py` | As etapas: análise exploratória, baselines, treino, ajuste, teste, erros, tabelas, Kaggle e extras |
| `pipeline/` (demais) | Dados e partição, métrica oficial (`recodai_f1.py`), pós-processamento, perda, redes, autocorrelação e SIFT |
| `splits/` | Partições 70/15/15, agrupadas por `case_id`, estratificadas pela classe, semente 42 |
| `runs/` | Configuração, curva de treino e ajuste de cada modelo |
| `resultados_val/`, `resultados_teste/` | Predições, métricas, análise de erros e baselines |
| `extras/` | Robustez a JPEG, redução e ruído (validação) e mapas do que o modelo final aprendeu |
| `relatorio/tabelas.tex` | Tabelas do relatório em LaTeX, geradas pelo `7_tabelas.py` |
| `kaggle/submissao.ipynb` | Notebook de submissão |

## Submissão no Kaggle

1. Rode `uv run python 8_exportar_kaggle.py` e suba `kaggle/upload/` como um dataset do Kaggle.
2. Abra `kaggle/submissao.ipynb` e adicione esse dataset e o da competição como input.
3. Rode com GPU T4 e internet desligada.

O notebook não depende de `timm` nem de `transformers`, porque o modelo vai exportado em TorchScript.

# Trabalho 3: Detecção de cópia-colagem em imagens científicas

Segmentação de regiões duplicadas para a competição [Recod.ai/LUC](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection). Comparamos três modelos treinados com BCE + Dice:

- **SegFormer-B2:** um ViT.
- **SegFormer-B2 + autocorrelação:** o mesmo ViT com um módulo que procura, nas features da própria imagem, regiões quase idênticas (inspirado na BusterNet).
- **ConvNeXtV2-T + UperNet:** uma CNN.

| Modelo | S validação | S teste | Kaggle (privado / público) |
|---|---|---|---|
| Baseline: tudo autêntico | 0,459 | 0,459 | — |
| ConvNeXtV2-T + UperNet | 0,569 | 0,585 | — |
| SegFormer-B2 | 0,738 | 0,731 | 0,109 / 0,132 |
| **SegFormer-B2 + autocorrelação** | **0,763** | **0,763** | **0,249 / 0,200** |

S é o escore oficial da competição (oF1 com casamento húngaro). As tabelas completas estão em [tabelas.tex](tabelas.tex), em LaTeX: métricas de imagem e pixel, ablação, limiares, análise de erros e custo. A análise exploratória está em [eda/](eda). As predições do modelo final no teste estão em [predicoes_teste.csv](predicoes_teste.csv), e `python score.py predicoes_teste.csv` calcula o S com a métrica oficial.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `common/` | Dataset e split, perda, métricas (a métrica oficial em `recodai_f1.py`), treino, inferência e autocorrelação (`selfcorr.py`) |
| `CNN/`, `ViT/` | Modelos e scripts de treino |
| `SIFT/` | Baseline clássico: autocorrespondência SIFT (g2NN + RANSAC afim, como em Amerini et al., 2011), ajustado na validação |
| `train.sh`, `tune.py` | Treino e ajuste do pós-processamento na validação |
| `predict.sh`, `predict.py`, `score.py` | Predição (validação, teste ou pasta de imagens) e escore S de um CSV |
| `eda.py`, `analise_erros.py` | Análise exploratória e análise de erros |
| `tabela_resultados.py`, `gerar_tabelas.py` | Tabelas em Markdown e em LaTeX |
| `export_kaggle.py`, `kaggle/` | Exportação para TorchScript e notebooks de submissão |
| `splits/` | Partições 70/15/15, agrupadas por `case_id`, com semente 42 |

## Como rodar

Baixe os dados da competição para `recodai-luc-scientific-image-forgery-detection/` dentro desta pasta e instale as dependências:

```bash
kaggle competitions download -c recodai-luc-scientific-image-forgery-detection && unzip -q recodai-luc-*.zip -d recodai-luc-scientific-image-forgery-detection
pip install -r requirements.txt
```

Todos os comandos rodam a partir desta pasta.

```bash
python eda.py                                    # análise exploratória -> eda/
bash train.sh vit vit_selfcorr cnn sift          # treina e ajusta o pós-processamento na validação
bash predict.sh                                  # teste uma única vez: melhor modelo na validação e baseline SIFT

# ablação: uma mudança por vez sobre o modelo com autocorrelação (também --no-flip, --no-supplemental)
python ViT/train.py --self-corr --no-jpeg --out ablation/vit_no_jpeg && python tune.py --run-dir ablation/vit_no_jpeg
python ViT/train.py --self-corr --dice-weight 0 --out ablation/vit_bce_only && python tune.py --run-dir ablation/vit_bce_only

# teste de um modelo específico e análise de erros
python predict.py --run-dir runs/vit_selfcorr --split test --out resultados_teste/vit_selfcorr.csv
python analise_erros.py resultados_teste/*.csv
python tabela_resultados.py && python gerar_tabelas.py
```

O baseline SIFT não tem pesos e roda só na CPU. O `SIFT/tune.py` escolhe os parâmetros na validação e grava `resultados_val/sift.metrics.json`; o `SIFT/predict.py` lê esse arquivo e gera `resultados_teste/sift.csv` e `sift.metrics.json`. O `python SIFT/test_sift.py` confere o método em cópias sintéticas, sem precisar dos dados.

Os checkpoints ficam em `ViT/checkpoints`, `runs/vit_selfcorr`, `CNN/checkpoints` e `ablation/`. Eles não estão no repositório.

## Submissão no Kaggle

```bash
python export_kaggle.py ViT/checkpoints runs/vit_selfcorr    # -> kaggle/upload/
```

1. Suba `kaggle/upload/` como um dataset do Kaggle.
2. Abra `kaggle/submission_vit_selfcorr.ipynb` (ou `submission_vit.ipynb`) e adicione esse dataset e o da competição como input.
3. Rode com GPU T4 e internet desligada.

O notebook não depende de `timm` nem de `transformers`, porque o modelo vai exportado em TorchScript.

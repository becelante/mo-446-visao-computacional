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

S é o escore oficial da competição (oF1 com casamento húngaro). As tabelas completas estão em [RESULTADOS.md](RESULTADOS.md) (métricas de imagem e pixel, ablação, limiares, análise de erros e custo) e em [tabelas.tex](tabelas.tex), em LaTeX. A análise exploratória está em [eda/](eda).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `common/` | Dataset e split, perda, métricas (a métrica oficial em `recodai_f1.py`), treino, inferência e autocorrelação (`selfcorr.py`) |
| `CNN/`, `ViT/` | Modelos e scripts de treino |
| `train.sh`, `ablation.sh`, `tune.py` | Treino, ablação e ajuste do pós-processamento na validação |
| `predict.py`, `score.py` | Predição (validação, teste ou pasta de imagens) e escore S de um CSV |
| `eda.py`, `analise_erros.py` | Análise exploratória e análise de erros |
| `tabela_resultados.py`, `gerar_tabelas.py` | Tabelas em Markdown e em LaTeX |
| `export_kaggle.py`, `kaggle/` | Exportação para TorchScript e notebooks de submissão |
| `slurm/` | Jobs do cluster (partição rtx8000) |
| `splits/` | Partições 70/15/15, agrupadas por `case_id`, com semente 42 |

## Como rodar

Baixe os dados da competição para `recodai-luc-scientific-image-forgery-detection/` dentro desta pasta e instale as dependências:

```bash
kaggle competitions download -c recodai-luc-scientific-image-forgery-detection && unzip -q recodai-luc-*.zip -d recodai-luc-scientific-image-forgery-detection
pip install -r requirements.txt
```

Todos os comandos rodam a partir desta pasta. No cluster, use `sbatch slurm/<job>.sh`; os jobs têm os mesmos nomes dos passos abaixo.

```bash
python eda.py                                    # análise exploratória -> eda/
bash train.sh vit vit_selfcorr cnn               # treina e ajusta o pós-processamento na validação
bash ablation.sh no_jpeg bce_only                # ablação do modelo com autocorrelação

# validação e teste (o teste roda uma única vez, no fim)
python predict.py --run-dir runs/vit_selfcorr --split test --out resultados_teste/vit_selfcorr.csv
python analise_erros.py resultados_teste/*.csv
python tabela_resultados.py && python gerar_tabelas.py
```

Os checkpoints ficam em `ViT/checkpoints`, `runs/vit_selfcorr`, `CNN/checkpoints` e `ablation/`. Eles não estão no repositório.

## Submissão no Kaggle

```bash
python export_kaggle.py ViT/checkpoints runs/vit_selfcorr    # -> kaggle/upload/
```

1. Suba `kaggle/upload/` como um dataset do Kaggle.
2. Abra `kaggle/submission_vit_selfcorr.ipynb` (ou `submission_vit.ipynb`) e adicione esse dataset e o da competição como input.
3. Rode com GPU T4 e internet desligada.

O notebook não depende de `timm` nem de `transformers`, porque o modelo vai exportado em TorchScript.

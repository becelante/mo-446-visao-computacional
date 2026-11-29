#!/usr/bin/env bash
# Etapa 5: run the final pipeline ONCE on the test split and score it with the official metric.
# The architecture with the best validation S is chosen automatically (postproc.json from tune.py).
set -euo pipefail
cd "$(dirname "$0")"

python predict.py --split test --out predicoes_teste.csv   # also writes predicoes_teste.metrics.json
python score.py predicoes_teste.csv

# Classical baseline (Etapa 2): same split, same metric
python SIFT/predict.py --split test --out resultados_teste/sift.csv --workers ${WORKERS:-8}
python score.py resultados_teste/sift.csv

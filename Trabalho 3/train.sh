#!/usr/bin/env bash
# Etapas 2 a 4: tudo o que usa só treino e validação. Passos já feitos são pulados (apague runs/<modelo> para refazer).
set -euo pipefail
cd "$(dirname "$0")"
uv run python 2_baselines.py
uv run python 3_treino.py
uv run python 4_ajuste_validacao.py
